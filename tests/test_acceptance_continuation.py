"""Regression checks for source changes and late waveform cancellation."""
from array import array
from pathlib import Path
import os
import sys
import unittest
from unittest import mock
import wave

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oar import waveform
from oar.timeline import SampleSpan


class WaveformContinuationTests(unittest.TestCase):
    def setUp(self):
        self.output = ROOT / 'test-output' / 'continuation-waveform'
        self.output.mkdir(parents=True, exist_ok=True)
        self.path = self.output / f'{self._testMethodName}.wav'
        self.write_source(1000)

    def write_source(self, value):
        with wave.open(str(self.path), 'wb') as stream:
            stream.setparams((1, 2, 16000, 128, 'NONE', ''))
            samples = array('h', [value] * 128)
            if sys.byteorder != 'little':
                samples.byteswap()
            stream.writeframes(samples.tobytes())

    def mutate_timestamp(self):
        stat = self.path.stat()
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    def test_source_changed_during_tile_is_rejected_and_not_cached(self):
        cache = waveform.WaveformCache(block_frames=32)
        original = waveform.read_blocks

        def changing_reader(*args, **kwargs):
            yield from original(*args, **kwargs)
            self.mutate_timestamp()

        with mock.patch.object(waveform, 'read_blocks', changing_reader):
            with self.assertRaisesRegex(ValueError, 'changed'):
                cache.get_or_compute_tile(self.path, 0, 1, 0)
        self.assertEqual(cache.entry_count, 0)
        self.assertEqual(cache.current_bytes, 0)
        self.write_source(2000)
        tile, hit = cache.get_or_compute_tile(self.path, 0, 1, 0)
        self.assertFalse(hit)
        self.assertEqual(max(tile.maxs), 2000)

    def test_cached_view_rejects_source_changed_between_tiles(self):
        cache = waveform.WaveformCache(tile_buckets=32)
        cache.render_view(self.path, 0, SampleSpan(0, 128), 128)
        original = cache.get_or_compute_tile
        calls = 0

        def changing_tile(*args, **kwargs):
            nonlocal calls
            result = original(*args, **kwargs)
            calls += 1
            if calls == 2:
                self.mutate_timestamp()
            return result

        with mock.patch.object(cache, 'get_or_compute_tile', changing_tile):
            with self.assertRaisesRegex(ValueError, 'changed'):
                cache.render_view(self.path, 0, SampleSpan(0, 128), 128)

    def test_cancellation_after_final_read_does_not_publish_tile(self):
        cache = waveform.WaveformCache(block_frames=32)
        original = waveform.read_blocks
        cancelled = False

        def cancelling_reader(*args, **kwargs):
            nonlocal cancelled
            yield from original(*args, **kwargs)
            cancelled = True

        with mock.patch.object(waveform, 'read_blocks', cancelling_reader):
            with self.assertRaises(waveform.WaveformCancelled):
                cache.get_or_compute_tile(self.path, 0, 1, 0,
                                          is_cancelled=lambda: cancelled)
        self.assertEqual(cache.entry_count, 0)

    def test_quota_counts_python_peak_storage(self):
        cache = waveform.WaveformCache(max_bytes=1000, tile_buckets=64)
        tile, _ = cache.get_or_compute_tile(self.path, 0, 1, 0)
        storage = (sys.getsizeof(tile) + sys.getsizeof(tile.mins)
                   + sys.getsizeof(tile.maxs)
                   + sum(sys.getsizeof(value) for value in tile.mins)
                   + sum(sys.getsizeof(value) for value in tile.maxs))
        self.assertGreaterEqual(tile.nbytes, storage)
        self.assertEqual(cache.entry_count, 0)
        self.assertEqual(cache.current_bytes, 0)

    def test_cached_columns_match_exact_peaks_at_unaligned_boundaries(self):
        samples = array('h', [0] * 4096)
        # Outside viewport, then immediately before and after column boundaries.
        for frame, value in ((99, 30000), (162, 21000), (163, -22000),
                             (2099, 15000), (2100, -31000)):
            samples[frame] = value
        with wave.open(str(self.path), 'wb') as stream:
            stream.setparams((1, 2, 16000, 0, 'NONE', ''))
            stream.writeframes(samples.tobytes())
        cache = waveform.WaveformCache(block_frames=17)
        span = SampleSpan(100, 2100)
        exact = waveform.compute_minmax_columns(self.path, 0, span, 32,
                                                block_frames=17)
        for _ in range(2):
            cached = cache.render_view(self.path, 0, span, 32)
            self.assertEqual(cached.mins, exact.mins)
            self.assertEqual(cached.maxs, exact.maxs)

    def test_repeated_unaligned_view_reuses_exact_edges_without_audio_reads(self):
        cache = waveform.WaveformCache(block_frames=17)
        span = SampleSpan(3, 127)
        first = cache.render_view(self.path, 0, span, 3)
        with mock.patch.object(waveform, 'read_blocks', wraps=waveform.read_blocks) as reader:
            second = cache.render_view(self.path, 0, span, 3)
        self.assertEqual(reader.call_count, 0)
        self.assertEqual((first.mins, first.maxs), (second.mins, second.maxs))
        self.assertLessEqual(cache.current_bytes, cache.max_bytes)

    def test_edge_summaries_follow_source_invalidation_clear_and_quota(self):
        cache = waveform.WaveformCache(max_bytes=64 * 1024, block_frames=17)
        span = SampleSpan(3, 127)
        cache.render_view(self.path, 0, span, 3)
        self.write_source(2000)
        self.mutate_timestamp()
        fresh = cache.render_view(self.path, 0, span, 3)
        self.assertEqual(fresh.mins, (2000,) * 3)
        self.assertEqual(fresh.maxs, (2000,) * 3)
        for start in range(20):
            cache.render_view(self.path, 0, SampleSpan(start, start + 100), 3)
            self.assertLessEqual(cache.current_bytes, cache.max_bytes)
        cache.invalidate_path(self.path)
        self.assertEqual(cache.current_bytes, 0)
        cache.render_view(self.path, 0, span, 3)
        cache.clear()
        self.assertEqual(cache.current_bytes, 0)


if __name__ == '__main__':
    unittest.main()
