"""Profile windows must be computed while reading bounded audio blocks."""
from array import array
from dataclasses import replace
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from oar import profile
from oar.audio_io import probe
from oar.spectral import StftConfig
from oar.timeline import SampleSpan


class StreamingProfileTests(unittest.TestCase):
    def setUp(self):
        root = Path('test-output/profile-streaming')
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'source.wav'
        self.samples = [(round(10000*math.sin(i*.13)), round(9000*math.cos(i*.07))) for i in range(2048)]
        with wave.open(str(self.path), 'wb') as w:
            w.setparams((2, 2, 8000, 0, 'NONE', ''))
            w.writeframes(array('h', (v for frame in self.samples for v in frame)).tobytes())

    def test_profile_equals_reference_and_processes_before_full_read(self):
        span = SampleSpan(7, 1900)
        config = StftConfig(fft_size=64, hop_size=17)
        offsets = range(0, span.frames - 64 + 1, 17)
        window = profile.hann_window(64)
        expected = []
        for ch in (0, 1):
            sums = [0.0] * 64
            for off in offsets:
                bins = profile.fft_complex([self.samples[span.start_frame+off+i][ch]*window[i] for i in range(64)], 64)
                for i, value in enumerate(bins):
                    sums[i] += abs(value)**2 / len(offsets)
            expected.append(tuple(sums))
        original_read = profile.read_blocks
        original_fft = profile._frame_powers
        state = {'blocks': 0, 'first_fft': None}
        def blocks(path, span, block_frames):
            for block in original_read(path, span, block_frames=113):
                state['blocks'] += 1
                yield block
        def fft(*args):
            if state['first_fft'] is None:
                state['first_fft'] = state['blocks']
            return original_fft(*args)
        with patch.object(profile, 'read_blocks', side_effect=blocks), patch.object(profile, '_frame_powers', side_effect=fft):
            result = profile.learn_profile(self.path, span, config=config)
        # numpy FFT vs the legacy radix-2 reference: equal up to float rounding.
        self.assertEqual(len(result.power_bins), len(expected))
        for got, want in zip(result.power_bins, expected):
            self.assertEqual(len(got), len(want))
            peak = max(want)
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w, delta=peak * 1e-12)
        self.assertLess(state['first_fft'], state['blocks'])

    def test_changed_source_is_rejected_without_returning_profile(self):
        original_read = profile.read_blocks
        def blocks(path, span, block_frames):
            for block in original_read(path, span, block_frames=113):
                yield block
                stamp = self.path.stat()
                os.utime(self.path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
        with patch.object(profile, 'read_blocks', side_effect=blocks):
            with self.assertRaisesRegex(ValueError, 'changed'):
                profile.learn_profile(self.path, SampleSpan(0, 1900), config=StftConfig(fft_size=64, hop_size=16))

    def test_stale_audio_info_does_not_label_profile_with_wrong_format(self):
        actual = probe(self.path)
        for stale in (replace(actual, rate_hz=16000), replace(actual, channels=1)):
            with self.subTest(stale=stale):
                with self.assertRaisesRegex(ValueError, '(?i)format|changed|rate|channel'):
                    profile.learn_profile(self.path, SampleSpan(0, 256), info=stale,
                                          config=StftConfig(fft_size=64, hop_size=16))


if __name__ == '__main__':
    unittest.main()
