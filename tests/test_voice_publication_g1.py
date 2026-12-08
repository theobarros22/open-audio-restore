"""Voice model publication must honor cancellation and source identity."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import oar.backends.voice as voice
from oar.render import RenderCancelled
from test_model_contract import _make_manifest


class VoicePublication(unittest.TestCase):
    def setUp(self):
        root = Path('test-output/g1-voice')
        root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / 'source.wav'
        with wave.open(str(self.src), 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', ''))
            wav.writeframes(b'\0\0' * 400)
        self.adapter = voice.VoiceModelAdapter(_make_manifest(sample_rate_hz=16000), runner=lambda s, r, p: s)

    def test_cancel_during_quantization_never_publishes(self):
        cancel = [False]
        original = voice._quantize_normalized_channels
        def quantize(data):
            result = original(data)
            cancel[0] = True
            return result
        out = self.root / 'out.wav'
        with patch.object(voice, '_quantize_normalized_channels', side_effect=quantize):
            with self.assertRaises(RenderCancelled):
                self.adapter.process(self.src, output_paths={'treated': out}, is_cancelled=lambda: cancel[0])
        self.assertFalse(out.exists())

    def test_source_change_after_first_output_rolls_back(self):
        original = voice.write_wav_atomic
        first = self.root / 'a.wav'
        second = self.root / 'b.wav'
        def write(*args, **kwargs):
            result = original(*args, **kwargs)
            st = self.src.stat()
            os.utime(self.src, ns=(st.st_atime_ns, st.st_mtime_ns + 1000000000))
            return result
        with patch.object(voice, 'write_wav_atomic', side_effect=write):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.adapter.process(self.src, output_paths={'treated': first, 'residual': second})
        self.assertFalse(first.exists())
        self.assertFalse(second.exists())

    def test_preview_cancelled_after_inference_is_not_returned(self):
        cancel = [False]
        def emit(event):
            if event['progress'] >= 0.9:
                cancel[0] = True
        with self.assertRaises(RenderCancelled):
            self.adapter.process(self.src, on_event=emit, is_cancelled=lambda: cancel[0], return_samples=True)

    def test_cancel_during_chunk_generation_cleans_temp(self):
        cancel = [False]
        original = voice._iter_interleaved_pcm16_chunks
        def chunks(*args):
            for chunk in original(*args):
                cancel[0] = True
                yield chunk
        out = self.root / 'out.wav'
        with patch.object(voice, '_iter_interleaved_pcm16_chunks', side_effect=chunks):
            with self.assertRaises(RenderCancelled):
                self.adapter.process(self.src, output_paths={'treated': out}, is_cancelled=lambda: cancel[0])
        self.assertFalse(out.exists())
        self.assertEqual(list(self.root.glob('.oar-render-*')), [])

    def test_cancel_just_before_publish_cleans_temp(self):
        cancel = [False]
        original = voice.write_wav_atomic
        def write(*args, before_publish):
            def cancel_then_check():
                cancel[0] = True
                before_publish()
            return original(*args, before_publish=cancel_then_check)
        out = self.root / 'out.wav'
        with patch.object(voice, 'write_wav_atomic', side_effect=write):
            with self.assertRaises(RenderCancelled):
                self.adapter.process(self.src, output_paths={'treated': out}, is_cancelled=lambda: cancel[0])
        self.assertFalse(out.exists())
        self.assertEqual(list(self.root.glob('.oar-render-*')), [])

    def test_progress_failure_after_publication_rolls_back(self):
        out = self.root / 'out.wav'
        def callback(event):
            if event['progress'] == 1.0:
                raise RuntimeError('callback failed')
        with self.assertRaisesRegex(RuntimeError, 'callback failed'):
            self.adapter.process(self.src, output_paths={'treated': out}, on_event=callback)
        self.assertFalse(out.exists())

    def test_classic_progress_failure_after_publication_rolls_back(self):
        from oar.render import RenderRequest, render
        from oar.spectral import StftConfig
        out = self.root / 'classic.wav'
        def callback(event):
            if event['progress'] == 1.0:
                raise RuntimeError('callback failed')
        with self.assertRaisesRegex(RuntimeError, 'callback failed'):
            render(RenderRequest(source=self.src, output_paths={'treated': out},
                                 config=StftConfig(fft_size=64, hop_size=16)), on_event=callback)
        self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
