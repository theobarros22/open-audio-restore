"""Contracts for the local AI worker."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from oar.ai_worker import run_request


class WorkerRequestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Path("test-output").mkdir(exist_ok=True)

    def test_rejects_unknown_engine_before_loading_model(self):
        with tempfile.TemporaryDirectory(dir="test-output") as folder:
            request = {"engine": "unknown", "source": "x.wav", "output_dir": folder,
                       "model": "model", "start_frame": 0, "end_frame": 2}
            with self.assertRaisesRegex(ValueError, "engine"):
                run_request(request)

    def test_rejects_invalid_span_before_processing(self):
        with tempfile.TemporaryDirectory(dir="test-output") as folder:
            request = {"engine": "demucs", "source": "x.wav", "output_dir": folder,
                       "model": "model", "start_frame": 3, "end_frame": 2}
            with self.assertRaises(ValueError):
                run_request(request)

    def test_deepfilter_passes_span_and_output_paths_to_existing_adapter(self):
        with tempfile.TemporaryDirectory(dir="test-output") as folder:
            root = Path(folder).resolve()
            request = {"engine": "deepfilter", "source": str(root / "input.wav"),
                       "output_dir": str(root), "model": str(root / "model"),
                       "start_frame": 10, "end_frame": 20}
            with patch("oar.ai_worker.DeepFilterRunner"), patch("oar.ai_worker.VoiceModelAdapter") as adapter:
                result = run_request(request)
            args, kwargs = adapter.return_value.process.call_args
            self.assertEqual((args[1].start_frame, args[1].end_frame), (10, 20))
            self.assertEqual(kwargs["output_paths"]["treated"], root / "treated.wav")
            self.assertEqual(kwargs["output_paths"]["residual"], root / "residual.wav")
            self.assertEqual(result["engine"], "deepfilter")
