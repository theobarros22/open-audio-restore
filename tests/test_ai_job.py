"""Process isolation and output contracts for AI jobs."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
import wave

from oar.ai_job import run_ai_worker
from oar.render import RenderCancelled


class AIJobTests(unittest.TestCase):
    def setUp(self):
        root = Path("test-output/ai-job")
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "input.wav"
        with wave.open(str(self.source), "wb") as wav:
            wav.setparams((2, 2, 48000, 0, "NONE", ""))
            wav.writeframes(b"\0\0" * 200)
        self.script = self.root / "fake_worker.py"
        self.script.write_text(
            "import json, pathlib, shutil, sys\n"
            "r=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
            "out=pathlib.Path(r['output_dir'])\n"
            "for name in ('vocal.wav','accompaniment.wav'):\n"
            "    shutil.copyfile(r['source'], out/name)\n",
            encoding="utf-8",
        )
        self.request = {"engine": "demucs", "source": str(self.source),
                        "output_dir": str(self.root), "model": "model.th",
                        "start_frame": 0, "end_frame": 100}

    def test_accepts_verified_matching_outputs(self):
        outputs = run_ai_worker([sys.executable, str(self.script)], self.request)
        self.assertEqual(set(outputs), {"vocal", "accompaniment"})
        self.assertTrue(all(path.is_file() for path in outputs.values()))

    def test_rejects_wrong_duration(self):
        self.request["end_frame"] = 40
        with self.assertRaisesRegex(ValueError, "format"):
            run_ai_worker([sys.executable, str(self.script)], self.request)

    def test_cancel_before_launch(self):
        with self.assertRaises(RenderCancelled):
            run_ai_worker([sys.executable, str(self.script)], self.request, lambda: True)
        self.assertFalse((self.root / "vocal.wav").exists())

    def test_cancel_while_worker_is_running(self):
        self.script.write_text("import time; time.sleep(30)\n", encoding="utf-8")
        start = time.monotonic()
        with self.assertRaises(RenderCancelled):
            run_ai_worker([sys.executable, str(self.script)], self.request,
                          lambda: time.monotonic() - start > 0.3)
        self.assertLess(time.monotonic() - start, 10)
        self.assertFalse((self.root / "vocal.wav").exists())

    def test_rejects_source_modified_during_worker(self):
        self.script.write_text(
            "import json, pathlib, sys\n"
            "r=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
            "with open(r['source'], 'ab') as f: f.write(b'x')\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "input changed"):
            run_ai_worker([sys.executable, str(self.script)], self.request)
