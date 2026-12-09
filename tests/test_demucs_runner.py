"""Checks for local Demucs model loading."""
from pathlib import Path
import tempfile
import unittest

from oar.backends.demucs import DemucsRunner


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
