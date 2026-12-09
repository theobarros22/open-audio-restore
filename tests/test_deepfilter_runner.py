"""Checks for verified local DeepFilterNet assets."""
from pathlib import Path
import tempfile
import unittest

from oar.backends.deepfilter import DeepFilterRunner


class DeepFilterRunnerTests(unittest.TestCase):
    def test_missing_assets_fail_without_download(self):
        with tempfile.TemporaryDirectory(dir="test-output") as folder:
            with self.assertRaises(FileNotFoundError):
                DeepFilterRunner(Path(folder))

    def test_modified_assets_are_rejected(self):
        with tempfile.TemporaryDirectory(dir="test-output") as folder:
            root = Path(folder)
            (root / "checkpoints").mkdir()
            (root / "config.ini").write_text("modified", encoding="utf-8")
            (root / "checkpoints/model_120.ckpt.best").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum"):
                DeepFilterRunner(root)
