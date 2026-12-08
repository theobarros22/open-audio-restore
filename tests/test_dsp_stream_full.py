"""Streaming DSP agrees with the existing engine for actual audio."""
from array import array
from pathlib import Path
import random
import tempfile
import unittest
import wave
from unittest.mock import patch
import importlib
import builtins

from oar.profile import learn_profile
from oar.render import ProfileDenoiseOp, RenderRequest, SpectralGainOp, render
from oar.spectral import StftConfig
from oar.timeline import FrequencyBand, SampleSpan
from oar.render import RenderCancelled


class StreamingDSP(unittest.TestCase):
    def test_varied_mask_profile_and_late_selection(self):
        root = Path('test-output/dsp-stream-full')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as name:
            d = Path(name)
            source = d / 'fixture.wav'
            rng = random.Random(2749)
            samples = array('h', (rng.randint(-30000, 30000) for _ in range(50000)))
            with wave.open(str(source), 'wb') as wav:
                wav.setparams((1, 2, 8000, 0, 'NONE', ''))
                wav.writeframes(samples.tobytes())
            cfg = StftConfig(fft_size=256, hop_size=64)
            profile = learn_profile(source, SampleSpan(0, 4096), config=cfg, profile_id='p')
            mask = SpectralGainOp(SampleSpan(29000, 47000), FrequencyBand(100, 3200), -9)
            cases = ((mask,), (ProfileDenoiseOp('p', 10),),
                     (mask, ProfileDenoiseOp('p', 10)))
            for index, operations in enumerate(cases):
                span = SampleSpan(31003, 49999)
                a, b = d / f'a{index}.wav', d / f'b{index}.wav'
                args = dict(source=source, span=span, config=cfg, profiles={'p': profile},
                            operations=operations, block_frames=23)
                render(RenderRequest(**args, output_paths={'treated': a}))
                render(RenderRequest(**args, output_paths={'treated': b}, max_working_bytes=1300000))
                with wave.open(str(a), 'rb') as wa, wave.open(str(b), 'rb') as wb:
                    self.assertEqual(wa.readframes(wa.getnframes()), wb.readframes(wb.getnframes()))

    def test_disk_write_failure_removes_spool_and_allows_retry(self):
        root = Path('test-output/dsp-stream-full')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as name:
            directory = Path(name)
            source = directory / 'source.wav'
            with wave.open(str(source), 'wb') as f:
                f.setparams((1, 2, 8000, 0, 'NONE', ''))
                f.writeframes(b'\0\0' * 40000)
            cfg = StftConfig(fft_size=256, hop_size=64)
            op = SpectralGainOp(SampleSpan(0, 40000), FrequencyBand(0, 4000), -6)
            target = directory / 'treated.wav'
            request = RenderRequest(source=source, config=cfg, operations=(op,), block_frames=101,
                output_paths={'treated': target}, max_working_bytes=1300000)
            engine = importlib.import_module('oar.render')
            with patch.object(engine, 'write_wav_atomic', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    render(request)
            self.assertFalse(target.exists())
            self.assertFalse(list(directory.glob('.oar-dsp-*')))
            original_open = builtins.open
            class BrokenSpool:
                def __init__(self, handle):
                    self.handle = handle
                    self.name = handle.name
                def write(self, data):
                    raise OSError('disk full in spool')
                def close(self):
                    self.handle.close()
            def open_spool(path, mode='r', *args, **kwargs):
                handle = original_open(path, mode, *args, **kwargs)
                return BrokenSpool(handle) if mode == 'wb' and str(path).endswith('.pcm') else handle
            with patch('builtins.open', side_effect=open_spool):
                with self.assertRaisesRegex(OSError, 'disk full in spool'):
                    render(request)
            self.assertFalse(target.exists())
            self.assertFalse(list(directory.glob('.oar-dsp-*')))
            render(request)
            self.assertTrue(target.exists())

    def test_source_change_after_first_publication_rolls_back(self):
        root = Path('test-output/dsp-stream-full')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as name:
            directory = Path(name)
            source = directory / 'source.wav'
            with wave.open(str(source), 'wb') as f:
                f.setparams((1, 2, 8000, 0, 'NONE', ''))
                f.writeframes(b'\0\0' * 40000)
            cfg = StftConfig(fft_size=256, hop_size=64)
            op = SpectralGainOp(SampleSpan(0, 40000), FrequencyBand(0, 4000), -6)
            treated, residual = directory / 'treated.wav', directory / 'residual.wav'
            engine = importlib.import_module('oar.render')
            publish = engine._publish_without_overwrite
            def change(*args):
                publish(*args)
                with source.open('ab') as f:
                    f.write(b'changed')
            with patch.object(engine, '_publish_without_overwrite', side_effect=change):
                with self.assertRaisesRegex(ValueError, 'changed'):
                    render(RenderRequest(source=source, config=cfg, operations=(op,), block_frames=101,
                        outputs=('treated', 'residual'), output_paths={'treated': treated, 'residual': residual},
                        max_working_bytes=1300000))
            self.assertFalse(treated.exists())
            self.assertFalse(residual.exists())
            self.assertFalse(list(directory.glob('.oar-dsp-*')))

    def test_mask_at_source_edges_and_cancel(self):
        root = Path('test-output/dsp-stream-full')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as name:
            directory = Path(name)
            source = directory / 'edge.wav'
            samples = array('h', [0] * 40000)
            samples[0], samples[-1] = 30000, -30000
            with wave.open(str(source), 'wb') as f:
                f.setparams((1, 2, 8000, 0, 'NONE', ''))
                f.writeframes(samples.tobytes())
            cfg = StftConfig(fft_size=256, hop_size=64)
            op = SpectralGainOp(SampleSpan(0, 40000), FrequencyBand(0, 4000), -6)
            for span in (SampleSpan(0, 10000), SampleSpan(30003, 40000)):
                ref = directory / f'ref-{span.start_frame}.wav'
                out = directory / f'out-{span.start_frame}.wav'
                kwargs = dict(source=source, span=span, config=cfg, operations=(op,), block_frames=101)
                render(RenderRequest(**kwargs, output_paths={'treated': ref}))
                render(RenderRequest(**kwargs, output_paths={'treated': out}, max_working_bytes=1300000))
                with wave.open(str(ref), 'rb') as a, wave.open(str(out), 'rb') as b:
                    self.assertEqual(a.readframes(a.getnframes()), b.readframes(b.getnframes()))
            output = directory / 'cancelled.wav'
            counter = 0
            def cancel():
                nonlocal counter
                counter += 1
                return counter > 6
            with self.assertRaises(RenderCancelled):
                render(RenderRequest(source=source, config=cfg, operations=(op,), block_frames=101,
                    output_paths={'treated': output}, max_working_bytes=1300000), is_cancelled=cancel)
            self.assertFalse(output.exists())
            self.assertFalse(list(directory.glob('.oar-dsp-*')))

    def test_profile_mask_streamed_matches_existing_with_irregular_blocks(self):
        root = Path('test-output/dsp-stream-full')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            tmp = Path(tmp)
            source = tmp / 'source.wav'
            rng = random.Random(913)
            samples = array('h', (rng.randint(-15000, 15000) for _ in range(60000)))
            with wave.open(str(source), 'wb') as wav:
                wav.setparams((2, 2, 16000, 0, 'NONE', ''))
                wav.writeframes(samples.tobytes())
            cfg = StftConfig(fft_size=256, hop_size=64)
            profile = learn_profile(source, SampleSpan(0, 4096), config=cfg, profile_id='n')
            params = dict(source=source, span=SampleSpan(9011, 29003),
                config=cfg, profiles={'n': profile}, channels=(1, 0),
                operations=(ProfileDenoiseOp('n', 12), SpectralGainOp(
                    SampleSpan(10000, 21000), FrequencyBand(100, 2000), -8)),
                outputs=('treated', 'residual'), block_frames=113)
            reference = {n: tmp / ('ref-' + n + '.wav') for n in params['outputs']}
            streamed = {n: tmp / ('stream-' + n + '.wav') for n in params['outputs']}
            render(RenderRequest(**params, output_paths=reference))
            render(RenderRequest(**params, output_paths=streamed, max_working_bytes=1400000))
            for name in params['outputs']:
                with wave.open(str(reference[name]), 'rb') as a, wave.open(str(streamed[name]), 'rb') as b:
                    self.assertEqual(a.getparams(), b.getparams())
                    self.assertEqual(a.readframes(a.getnframes()), b.readframes(b.getnframes()))
