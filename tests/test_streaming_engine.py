"""Streaming identity export must stay bounded and preserve channels."""
from array import array
import hashlib
from pathlib import Path
import tempfile
import unittest
import wave
import random
from unittest.mock import patch

from oar.render import RenderRequest, render
from oar.timeline import SampleSpan
from oar.profile import learn_profile
from oar.spectral import StftConfig
from oar.render import ProfileDenoiseOp


class StreamingIdentityTests(unittest.TestCase):
    def setUp(self):
        root = Path('test-output/streaming-identity')
        root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.source = self.directory / 'source.wav'
        values = array('h', (v for i in range(40000) for v in (i % 1234, -(i % 1234))))
        with wave.open(str(self.source), 'wb') as f:
            f.setparams((2, 2, 8000, 0, 'NONE', ''))
            f.writeframes(values.tobytes())
        self.values = values

    def test_identity_selected_channel_streams_over_memory_budget(self):
        original = hashlib.sha256(self.source.read_bytes()).hexdigest()
        output = self.directory / 'treated.wav'
        residual = self.directory / 'residual.wav'
        request = RenderRequest(source=self.source, span=SampleSpan(13, 39001),
            channels=(1,), block_frames=97, max_working_bytes=1500000,
            outputs=('treated', 'residual'),
            output_paths={'treated': output, 'residual': residual})
        with patch('oar.render.fft_complex', side_effect=AssertionError('FFT not needed')):
            result = render(request)
        with wave.open(str(output), 'rb') as f:
            self.assertEqual((f.getnchannels(), f.getnframes()), (1, 38988))
            self.assertEqual(f.readframes(f.getnframes()), self.values[27:78002:2].tobytes())
        with wave.open(str(residual), 'rb') as f:
            self.assertEqual(f.readframes(f.getnframes()), b'\0\0' * 38988)
        self.assertEqual(result.frames, 38988)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), original)

    def test_cancelled_stream_rolls_back_all_outputs(self):
        out = self.directory / 'cancelled.wav'
        checks = 0
        def cancelled():
            nonlocal checks
            checks += 1
            return checks > 4
        from oar.render import RenderCancelled
        with self.assertRaises(RenderCancelled):
            render(RenderRequest(source=self.source, block_frames=97,
                                 max_working_bytes=1500000,
                                 output_paths={'treated': out}), is_cancelled=cancelled)
        self.assertFalse(out.exists())

    def test_reverse_channels_and_residual_first(self):
        original = self.directory / 'original.wav'
        residual = self.directory / 'residual.wav'
        render(RenderRequest(source=self.source, span=SampleSpan(13, 39001),
            channels=(1, 0), block_frames=97, max_working_bytes=1500000,
            outputs=('residual', 'treated'),
            output_paths={'residual': residual, 'treated': original}))
        expected = array('h')
        for i in range(13, 39001):
            expected.extend((self.values[2*i+1], self.values[2*i]))
        with wave.open(str(original), 'rb') as f:
            self.assertEqual(f.readframes(f.getnframes()), expected.tobytes())
        with wave.open(str(residual), 'rb') as f:
            self.assertEqual(f.readframes(f.getnframes()), bytes(38988 * 4))

    def test_source_change_after_first_publication_removes_outputs(self):
        treated = self.directory / 'treated.wav'
        residual = self.directory / 'residual.wav'
        import importlib
        engine = importlib.import_module('oar.render')
        original = engine._publish_without_overwrite
        def publish_and_change(*args):
            original(*args)
            with self.source.open('ab') as f:
                f.write(b'change')
        with patch.object(engine, '_publish_without_overwrite', side_effect=publish_and_change):
            with self.assertRaisesRegex(ValueError, 'changed'):
                render(RenderRequest(source=self.source, block_frames=97,
                    max_working_bytes=1500000, outputs=('treated', 'residual'),
                    output_paths={'treated': treated, 'residual': residual}))
        self.assertFalse(treated.exists())
        self.assertFalse(residual.exists())

    def test_profile_selection_matches_full_render_state(self):
        rng = random.Random(20261208)
        samples = array('h', (rng.randint(-4000, 4000) for _ in range(24576)))
        with wave.open(str(self.source), 'wb') as f:
            f.setparams((1, 2, 16000, 0, 'NONE', ''))
            f.writeframes(samples.tobytes())
        cfg = StftConfig(fft_size=256, hop_size=64)
        profile = learn_profile(self.source, SampleSpan(0, 4096), config=cfg, profile_id='noise')
        params = dict(source=self.source, config=cfg,
            operations=(ProfileDenoiseOp('noise', limit_db=12),),
            profiles={'noise': profile})
        whole = render(RenderRequest(**params), return_samples=True).treated_float[0]
        span = SampleSpan(10003, 12003)
        part = render(RenderRequest(**params, span=span), return_samples=True).treated_float[0]
        difference = max(abs(a-b) for a,b in zip(whole[span.start_frame:span.end_frame], part))
        self.assertLess(difference, 1e-8)

    def test_cancel_after_first_output_rolls_back_both(self):
        treated = self.directory / 'treated.wav'
        residual = self.directory / 'residual.wav'
        import importlib
        engine = importlib.import_module('oar.render')
        original = engine._publish_without_overwrite
        cancelled = False
        def publish_and_cancel(*args):
            nonlocal cancelled
            original(*args)
            cancelled = True
        from oar.render import RenderCancelled
        with patch.object(engine, '_publish_without_overwrite', side_effect=publish_and_cancel):
            with self.assertRaises(RenderCancelled):
                render(RenderRequest(source=self.source, block_frames=97,
                    max_working_bytes=1500000, outputs=('treated', 'residual'),
                    output_paths={'treated': treated, 'residual': residual}),
                    is_cancelled=lambda: cancelled)
        self.assertFalse(treated.exists())
        self.assertFalse(residual.exists())

    def test_source_change_during_second_output_rolls_back(self):
        import importlib
        engine = importlib.import_module('oar.render')
        original = engine.read_blocks
        calls = 0
        def changing_reader(*args, **kwargs):
            nonlocal calls
            calls += 1
            current = calls
            for index, block in enumerate(original(*args, **kwargs)):
                yield block
                if current == 2 and index == 0:
                    with self.source.open('ab') as f:
                        f.write(b'change')
        treated = self.directory / 'treated.wav'
        residual = self.directory / 'residual.wav'
        with patch.object(engine, 'read_blocks', side_effect=changing_reader):
            with self.assertRaisesRegex(ValueError, 'changed'):
                render(RenderRequest(source=self.source, block_frames=97,
                    max_working_bytes=1500000, outputs=('treated', 'residual'),
                    output_paths={'treated': treated, 'residual': residual}))
        self.assertFalse(treated.exists())
        self.assertFalse(residual.exists())
