"""Publication cancellation and source identity for the experimental stems adapter."""
import os
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import oar.backends.stems as stems
from oar.render import RenderCancelled


class StemsPublication(unittest.TestCase):
    def setUp(self):
        root = Path('test-output/g1-stems')
        root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / 'source.wav'
        with wave.open(str(self.src), 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', ''))
            wav.writeframes(b'\0\0' * 400)
        self.adapter = stems.StemsModelAdapter(replace(stems.STEMS_MODEL_MANIFESTS['mdx-net-inst-hq3-onnx'], sample_rate_hz=16000),
                                              runner=lambda s, r, p: (list(s), None))

    def test_cancel_during_quantization(self):
        cancelled = [False]
        original = stems._interleave_pcm16_bytes
        def quantize(*args):
            result = original(*args)
            cancelled[0] = True
            return result
        out = self.root / 'out.wav'
        with patch.object(stems, '_interleave_pcm16_bytes', side_effect=quantize):
            with self.assertRaises(RenderCancelled):
                self.adapter.process(self.src, output_paths={'vocal': out}, is_cancelled=lambda: cancelled[0])
        self.assertFalse(out.exists())

    def test_changed_source_after_first_output_rolls_back(self):
        original = stems.write_wav_atomic
        a, b = self.root / 'a.wav', self.root / 'b.wav'
        def write(*args, **kwargs):
            result = original(*args, **kwargs)
            st = self.src.stat()
            os.utime(self.src, ns=(st.st_atime_ns, st.st_mtime_ns + 1000000000))
            return result
        with patch.object(stems, 'write_wav_atomic', side_effect=write):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.adapter.process(self.src, output_paths={'vocal': a, 'accompaniment': b})
        self.assertFalse(a.exists())
        self.assertFalse(b.exists())

    def test_cancel_before_publication_cleans_temp(self):
        cancelled = [False]
        original = stems.write_wav_atomic
        def write(*args, before_publish=None):
            def cancel_then_check():
                cancelled[0] = True
                if before_publish:
                    before_publish()
            return original(*args, before_publish=cancel_then_check)
        out = self.root / 'out.wav'
        with patch.object(stems, 'write_wav_atomic', side_effect=write):
            with self.assertRaises(RenderCancelled):
                self.adapter.process(self.src, output_paths={'vocal': out}, is_cancelled=lambda: cancelled[0])
        self.assertFalse(out.exists())
        self.assertEqual(list(self.root.glob('.oar-render-*')), [])

    def test_terminal_callback_failure_rolls_back(self):
        out = self.root / 'out.wav'
        def callback(event):
            if event['progress'] == 1.0:
                raise RuntimeError('callback failed')
        with self.assertRaisesRegex(RuntimeError, 'callback failed'):
            self.adapter.process(self.src, output_paths={'vocal': out}, on_event=callback)
        self.assertFalse(out.exists())

    def test_cancel_during_output_stream_cleans_temp(self):
        cancelled = [False]
        original = stems.write_wav_atomic
        def write(dest, rate, channels, chunks, *, before_publish):
            def interrupt_chunks():
                for chunk in chunks:
                    cancelled[0] = True
                    yield chunk
            return original(dest, rate, channels, interrupt_chunks(), before_publish=before_publish)
        out = self.root / 'out.wav'
        with patch.object(stems, 'write_wav_atomic', side_effect=write):
            with self.assertRaises(RenderCancelled):
                self.adapter.process(self.src, output_paths={'vocal': out}, is_cancelled=lambda: cancelled[0])
        self.assertFalse(out.exists())
        self.assertEqual(list(self.root.glob('.oar-render-*')), [])

    def test_cancel_at_completion_without_outputs(self):
        cancelled = [False]
        def callback(event):
            if event['progress'] == 1.0:
                cancelled[0] = True
        with self.assertRaises(RenderCancelled):
            self.adapter.process(self.src, on_event=callback, is_cancelled=lambda: cancelled[0])

    def test_disk_failure_on_second_output_rolls_back_and_retry_succeeds(self):
        original = stems.write_wav_atomic
        a, b = self.root / 'a.wav', self.root / 'b.wav'
        count = [0]
        def fail_second(*args, **kwargs):
            count[0] += 1
            if count[0] == 2:
                raise OSError('simulated disk failure')
            return original(*args, **kwargs)
        with patch.object(stems, 'write_wav_atomic', side_effect=fail_second):
            with self.assertRaisesRegex(OSError, 'simulated disk failure'):
                self.adapter.process(self.src, output_paths={'vocal': a, 'accompaniment': b})
        self.assertFalse(a.exists())
        self.assertFalse(b.exists())
        self.adapter.process(self.src, output_paths={'vocal': a, 'accompaniment': b})
        self.assertTrue(a.is_file())
        self.assertTrue(b.is_file())

    def test_source_changes_just_before_publication(self):
        original = stems.write_wav_atomic
        out = self.root / 'out.wav'
        def write(*args, before_publish):
            def change_then_check():
                stat = self.src.stat()
                os.utime(self.src, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
                before_publish()
            return original(*args, before_publish=change_then_check)
        with patch.object(stems, 'write_wav_atomic', side_effect=write):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.adapter.process(self.src, output_paths={'vocal': out})
        self.assertFalse(out.exists())
        self.assertEqual(list(self.root.glob('.oar-render-*')), [])

    def test_cancel_at_completion_rolls_back_all_outputs(self):
        cancelled = [False]
        a, b = self.root / 'a.wav', self.root / 'b.wav'
        def callback(event):
            if event['progress'] == 1.0:
                cancelled[0] = True
        with self.assertRaises(RenderCancelled):
            self.adapter.process(self.src, output_paths={'vocal': a, 'accompaniment': b},
                                 on_event=callback, is_cancelled=lambda: cancelled[0])
        self.assertFalse(a.exists())
        self.assertFalse(b.exists())
