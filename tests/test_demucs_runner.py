"""Checks for local Demucs model loading."""
from pathlib import Path
from importlib.util import find_spec
import tempfile
import unittest

from oar.backends.demucs import DemucsRunner, _resample_channels


class DemucsRunnerTests(unittest.TestCase):
    def test_missing_model_fails_without_downloading(self):
        with tempfile.TemporaryDirectory(dir="test-output") as folder:
            model = Path(folder) / "missing.th"
            with self.assertRaises(FileNotFoundError):
                DemucsRunner(model)

    def test_unverified_weights_are_rejected(self):
        with tempfile.TemporaryDirectory(dir="test-output") as folder:
            model = Path(folder) / "955717e8-8726e21a.th"
            model.write_bytes(b"not official weights")
            with self.assertRaisesRegex(ValueError, "checksum"):
                DemucsRunner(model)

    @unittest.skipUnless(find_spec("scipy"), "scipy required for polyphase resampling")
    def test_polyphase_round_trip_preserves_duration_and_channel_polarity(self):
        impulse = [0.0] * 48000
        impulse[24000] = 0.75
        channels = [impulse, [-value for value in impulse]]
        model_input = _resample_channels(channels, 48000, 44100)
        self.assertEqual([len(channel) for channel in model_input], [44100, 44100])
        result = _resample_channels(model_input, 44100, 48000)
        self.assertEqual([len(channel) for channel in result], [48000, 48000])
        peak = max(range(48000), key=lambda index: abs(result[0][index]))
        self.assertEqual(peak, 24000)
        self.assertGreater(result[0][peak], 0.5)
        self.assertAlmostEqual(result[0][peak], -result[1][peak], places=6)
