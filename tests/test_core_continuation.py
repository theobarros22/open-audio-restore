"""Regression checks for render publication and durable edit revisions."""
from array import array
from dataclasses import replace
import importlib
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from oar.history import EditHistory
from oar.project import Project, save_project, load_project, resolve_project_source
from oar.render import RenderCancelled, RenderRequest, render
from oar.spectral import StftConfig
from oar.spectral import SourceFingerprint
from oar.timeline import SampleSpan
render_module = importlib.import_module('oar.render')


class CoreContinuationTests(unittest.TestCase):
    def setUp(self):
        root = Path('test-output/core-continuation')
        root.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(dir=root))
        self.source = self.root / 'source.wav'
        self.left = array('h', range(256))
        self.right = array('h', (-v for v in range(256)))
        pcm = array('h', [0]) * 512
        pcm[::2], pcm[1::2] = self.left, self.right
        with wave.open(str(self.source), 'wb') as wav:
            wav.setparams((2, 2, 8000, 0, 'NONE', ''))
            wav.writeframes(pcm.tobytes())

    def request(self, **kwargs):
        return RenderRequest(self.source, config=StftConfig(64, 16), **kwargs)

    def test_region_channels_have_identical_preview_and_export(self):
        dest = self.root / 'right.wav'
        request = self.request(span=SampleSpan(17, 233), channels=(1,))
        preview = render(request, return_samples=True)
        exported = render(replace(request, output_paths={'treated': dest}))
        self.assertEqual((preview.channels, exported.channels), (1, 1))
        with wave.open(str(dest), 'rb') as wav:
            self.assertEqual((wav.getnchannels(), wav.getnframes()), (1, 216))
            self.assertEqual(wav.readframes(216), array('h', (round(v) for v in preview.treated_float[0])).tobytes())
        self.assertEqual(array('h', (round(v) for v in preview.treated_float[0])), self.right[17:233])

    def test_cancel_during_final_hash_never_publishes(self):
        dest = self.root / 'cancelled.wav'
        cancelled = False
        original = render_module._sha256_file
        def hash_and_cancel(path):
            nonlocal cancelled
            result = original(path)
            cancelled = True
            return result
        with patch.object(render_module, '_sha256_file', hash_and_cancel):
            with self.assertRaises(RenderCancelled):
                render(self.request(output_paths={'treated': dest}), is_cancelled=lambda: cancelled)
        self.assertFalse(dest.exists())
        self.assertEqual(list(self.root.glob('.oar-render-*')), [])

    def test_source_change_during_final_hash_never_publishes(self):
        dest = self.root / 'stale.wav'
        original = render_module._sha256_file
        def hash_and_mutate(path):
            result = original(path)
            with self.source.open('ab') as stream:
                stream.write(b'changed')
            return result
        with patch.object(render_module, '_sha256_file', hash_and_mutate):
            with self.assertRaisesRegex(ValueError, 'changed'):
                render(self.request(output_paths={'treated': dest}))
        self.assertFalse(dest.exists())

    def test_cancel_between_write_chunks_removes_temporary(self):
        dest = self.root / 'chunk-cancel.wav'
        cancelled = False
        original = render_module._iter_interleaved_pcm16_chunks
        def chunks_and_cancel(*args):
            nonlocal cancelled
            for chunk in original(*args):
                yield chunk
                cancelled = True
        with patch.object(render_module, '_iter_interleaved_pcm16_chunks', chunks_and_cancel):
            with self.assertRaises(RenderCancelled):
                render(self.request(output_paths={'treated': dest}, block_frames=17), is_cancelled=lambda: cancelled)
        self.assertFalse(dest.exists())
        self.assertEqual(list(self.root.glob('.oar-render-*')), [])

    def test_cancel_after_last_publication_rolls_back_output(self):
        dest = self.root / 'last-cancel.wav'
        cancelled = False
        original = render_module._publish_without_overwrite
        def publish_and_cancel(*args):
            nonlocal cancelled
            original(*args)
            cancelled = True
        with patch.object(render_module, '_publish_without_overwrite', publish_and_cancel):
            with self.assertRaises(RenderCancelled):
                render(self.request(output_paths={'treated': dest}), is_cancelled=lambda: cancelled)
        self.assertFalse(dest.exists())

    def test_disk_failure_preserves_source_and_allows_retry(self):
        dest = self.root / 'retry.wav'
        original = self.source.read_bytes()
        with patch.object(render_module, '_publish_without_overwrite', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                render(self.request(output_paths={'treated': dest}))
        self.assertFalse(dest.exists())
        self.assertEqual(list(self.root.glob('.oar-render-*')), [])
        self.assertEqual(self.source.read_bytes(), original)
        render(self.request(output_paths={'treated': dest}))
        self.assertTrue(dest.exists())

    def test_cancel_during_preview_quantization_is_observed(self):
        cancelled = False
        original = render_module._quantize_channels
        def quantize_and_cancel(*args):
            nonlocal cancelled
            result = original(*args)
            cancelled = True
            return result
        with patch.object(render_module, '_quantize_channels', quantize_and_cancel):
            with self.assertRaises(RenderCancelled):
                render(self.request(), return_samples=True, is_cancelled=lambda: cancelled)

    def test_relink_verifies_hash_and_rejects_unverified_legacy(self):
        project = Project(source_path=str(self.source), source_fingerprint=SourceFingerprint.from_path(self.source), rate_hz=8000, channels=2, frames=256)
        copy = self.root / 'copy.wav'
        copy.write_bytes(self.source.read_bytes())
        with self.assertRaisesRegex(ValueError, 'hash'):
            resolve_project_source(project, copy)
        verified = replace(project, source_sha256=hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(resolve_project_source(verified, copy), copy.resolve())
        data = bytearray(copy.read_bytes())
        data[-1] ^= 1
        copy.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'hash'):
            resolve_project_source(verified, copy)
        save_project(self.root / 'verified.oar.json', verified)
        self.assertEqual(load_project(self.root / 'verified.oar.json').source_sha256, verified.source_sha256)

    def test_history_owns_nested_snapshots(self):
        operation = {'type': 'edit', 'nested': {'gain': -6}}
        project = Project(operations=(operation,))
        history = EditHistory(project)
        operation['nested']['gain'] = 20
        self.assertEqual(history.current_project.operations[0]['nested']['gain'], -6)
        current = history.current_project
        current.operations[0]['nested']['gain'] = 30
        self.assertEqual(history.current_project.operations[0]['nested']['gain'], -6)

    def test_active_revision_roundtrip_without_undo_stack(self):
        history = EditHistory(Project())
        entry = history.commit(Project(operations=({'type': 'edit'},)), 'edit')
        path = self.root / 'session.oar.json'
        save_project(path, entry.project)
        reopened = EditHistory(load_project(path))
        self.assertEqual(reopened.revision_id, entry.revision_id)
        self.assertFalse(reopened.can_undo)
        self.assertGreater(reopened.commit(Project(), 'next').revision_id, entry.revision_id)

if __name__ == '__main__':
    unittest.main()
