"""Reject analysis assembled while the source is being changed."""
from array import array
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from oar import spectral
from oar.timeline import SampleSpan


class SpectralSourceChanges(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / 'test-output' / 'spectral-continuation'
        root.mkdir(parents=True, exist_ok=True)
        self.work = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.work.cleanup)
        self.source = Path(self.work.name) / 'source.wav'
        with wave.open(str(self.source), 'wb') as wav:
            wav.setparams((1, 2, 8000, 0, 'NONE', ''))
            wav.writeframes(array('h', [1000] * 4096).tobytes())
        self.cache = spectral.SpectrogramCache()

    def change_source(self):
        stat = self.source.stat()
        with self.source.open('r+b') as handle:
            handle.seek(44)
            handle.write(b'\x00\x00')
        os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))

    def test_changed_tile_is_not_cached_and_retry_succeeds(self):
        original = spectral.analyze_tile

        def analyze_then_change(*args, **kwargs):
            tile = original(*args, **kwargs)
            self.change_source()
            return tile

        with patch.object(spectral, 'analyze_tile', side_effect=analyze_then_change):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.cache.get_or_compute_tile(self.source, 0, 0, 0)
        self.assertEqual(self.cache.current_bytes, 0)
        _, hit = self.cache.get_or_compute_tile(self.source, 0, 0, 0)
        self.assertFalse(hit)

    def test_view_rejects_change_between_tiles_even_on_cache_hit(self):
        original = self.cache.get_or_compute_tile
        self.cache.render_view(self.source, 0, SampleSpan(0, 4096), 32, 32)

        def get_then_change(*args, **kwargs):
            result = original(*args, **kwargs)
            self.change_source()
            return result

        with patch.object(self.cache, 'get_or_compute_tile', side_effect=get_then_change):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.cache.render_view(self.source, 0, SampleSpan(0, 4096), 32, 32)


if __name__ == '__main__':
    unittest.main()
