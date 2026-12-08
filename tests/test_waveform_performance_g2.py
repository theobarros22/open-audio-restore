"""Pan reuses precise source buckets, even when column edges move."""
from array import array
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave
import random
import os

from oar.timeline import SampleSpan
from oar.waveform import WaveformCache, compute_minmax_columns
import oar.waveform as waveform


class PanCacheTests(unittest.TestCase):
    def test_shifted_pan_reuses_bucket_audio_and_stays_exact(self):
        root = Path(__file__).resolve().parents[1] / 'test-output' / 'pan-g2'
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / 'source.wav'
            samples = array('h', ((i * 31) % 60001 - 30000 for i in range(20000)))
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((1, 2, 8000, 0, 'NONE', ''))
                wav.writeframes(samples.tobytes())
            cache = WaveformCache(max_bytes=2 * 1024 * 1024)
            cache.render_view(path, 0, SampleSpan(1000, 15000), 37)
            expected = compute_minmax_columns(path, 0, SampleSpan(1001, 15001), 37)
            with patch.object(waveform, 'read_blocks', wraps=waveform.read_blocks) as reads:
                actual = cache.render_view(path, 0, SampleSpan(1001, 15001), 37)
            self.assertEqual((actual.mins, actual.maxs), (expected.mins, expected.maxs))
            self.assertLess(reads.call_count, 5)
            self.assertLessEqual(cache.current_bytes, cache.max_bytes)

    def test_random_offsets_channels_and_small_budget_match_direct(self):
        root = Path(__file__).resolve().parents[1] / 'test-output' / 'pan-g2'
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / 'random.wav'
            rng = random.Random(61)
            samples = array('h', (rng.randrange(-32768, 32768) for _ in range(16000)))
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((2, 2, 8000, 0, 'NONE', ''))
                wav.writeframes(samples.tobytes())
            for budget in (4096, 1024 * 1024):
                cache = WaveformCache(max_bytes=budget, block_frames=17)
                for _ in range(60):
                    start = rng.randrange(0, 7999)
                    end = rng.randrange(start + 1, 8001)
                    width = rng.choice((1, 2, 17, 128))
                    channel = rng.randrange(2)
                    span = SampleSpan(start, end)
                    expected = compute_minmax_columns(path, channel, span, width, block_frames=17)
                    actual = cache.render_view(path, channel, span, width)
                    self.assertEqual((actual.mins, actual.maxs), (expected.mins, expected.maxs))
                    self.assertLessEqual(cache.current_bytes, budget)

    def test_invalidation_and_cancel_do_not_reuse_stale_raw_buckets(self):
        root = Path(__file__).resolve().parents[1] / 'test-output' / 'pan-g2'
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / 'source.wav'
            def write(value):
                with wave.open(str(path), 'wb') as wav:
                    wav.setparams((1, 2, 8000, 0, 'NONE', ''))
                    wav.writeframes(array('h', [value] * 4096).tobytes())
            write(123)
            cache = WaveformCache(max_bytes=1024 * 1024, block_frames=17)
            span = SampleSpan(3, 4000)
            cache.render_view(path, 0, span, 37)
            previous = path.stat().st_mtime_ns
            write(456)
            os.utime(path, ns=(previous + 1000000000, previous + 1000000000))
            fresh = cache.render_view(path, 0, span, 37)
            self.assertEqual(set(fresh.mins), {456})
            cache.clear()
            calls = 0
            def cancel():
                nonlocal calls
                calls += 1
                return calls > 30
            with self.assertRaises(waveform.WaveformCancelled):
                cache.render_view(path, 0, span, 37, is_cancelled=cancel)
            self.assertFalse(cache._raw_edges)

    def test_single_frame_peak_at_64_frame_index_boundary(self):
        root = Path(__file__).resolve().parents[1] / 'test-output' / 'pan-g2'
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / 'impulse.wav'
            data = array('h', [0] * 10000)
            data[3072] = 32767
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((1, 2, 8000, 0, 'NONE', ''))
                wav.writeframes(data.tobytes())
            cache = WaveformCache(max_bytes=1024 * 1024)
            for start in range(2940, 3100):
                span = SampleSpan(start, start + 6000)
                actual = cache.render_view(path, 0, span, 41)
                expected = compute_minmax_columns(path, 0, span, 41)
                self.assertEqual((actual.mins, actual.maxs), (expected.mins, expected.maxs))
