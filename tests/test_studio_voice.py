"""Studio "Melhorar voz" action: queueing, preview, export at source depth, project round trip."""
from pathlib import Path
import queue
import threading
import tempfile
import time
import tkinter as tk
import unittest
from unittest import mock

import numpy as np

import studio
from oar.audio_io import probe
from oar.backends.voice_render import VoiceEnhanceOp
from test_deepfilternet3 import SR, _db, _noisy_vowel, _read_wav, _require_model, _write_wav


class StudioVoiceTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        Path("test-output").mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=Path("test-output").resolve())
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "ws").mkdir()
        self.app = studio.Studio(self.root, self.dir / "ws")
        # Worker threads hand results to Tk via after(); without mainloop() the
        # test drains them itself on the main thread.
        self.calls = queue.Queue()
        self.app._schedule = lambda callback, *args: self.calls.put((callback, args))
        clean, noise = _noisy_vowel()
        self.clean = clean
        self.src = self.dir / "fala24.wav"
        _write_wav(self.src, np.stack([clean + noise, clean + noise], axis=1), SR, 3)
        self.assertTrue(self.app.open_wav(self.src))
        self._pump(lambda: self.app.info is not None)
        # Runs before the temporary folder is removed (cleanups are LIFO): on
        # Windows the WAV cannot be deleted while a background reader has it open.
        self.addCleanup(self._settle)

    def _settle(self):
        self.app._cancel_view_renders()
        for thread in threading.enumerate():
            if thread is not threading.main_thread() and thread.daemon:
                thread.join(timeout=30)

    def _pump(self, done, timeout=180.0):
        end = time.monotonic() + timeout
        while not done():
            if time.monotonic() > end:
                self.fail("Studio job did not finish in time.")
            while not self.calls.empty():
                callback, args = self.calls.get()
                callback(*args)
            self.root.update()
            time.sleep(0.01)

    def test_unavailable_model_changes_nothing(self):
        with mock.patch.object(studio, "voice_model_status", return_value={"status": "missing_weights"}):
            self.app.voice_enhance()
        self.assertFalse(self.app.render_job_active)
        self.assertEqual(self.app.operations, [])
        self.assertIn("indisponível", self.app.status.get())

    def test_invalid_fields_are_rejected(self):
        self.app.voice_limit_db.set("90")
        self.app.voice_enhance()
        self.assertEqual(self.app.operations, [])
        self.assertIn("Limite", self.app.status.get())

    def test_voice_on_selection_previews_exports_and_round_trips(self):
        _require_model(self)
        self.app.selection_span = studio.SampleSpan(SR // 4, 4 * SR)
        self.app.voice_limit_db.set("0")
        self.app.voice_enhance()
        self.assertTrue(self.app.render_job_active)
        self._pump(lambda: not self.app.render_job_active)
        self.assertIsInstance(self.app.operations[-1], VoiceEnhanceOp, self.app.status.get())
        self.assertIsNone(self.app.operations[-1].limit_db)
        self.assertIsNotNone(self.app.cleaned)
        preview = _read_wav(self.app.cleaned)
        self.assertEqual(probe(self.app.cleaned).sample_width, 2)
        quiet_inside = slice(SR // 2, int(0.9 * SR))
        quiet_outside = slice(0, SR // 5)
        dry = _read_wav(self.src)
        self.assertLess(_db(preview[quiet_inside, 0]), _db(dry[quiet_inside, 0]) - 20.0)
        self.assertAlmostEqual(_db(preview[quiet_outside, 0]), _db(dry[quiet_outside, 0]), delta=0.5)

        # Export at the source bit depth reuses the cached voice stage.
        out = self.dir / "export.wav"
        region = studio.Region("selection", 0, self.app.info.frames)
        self.app._start_region_render_job(region=region, destination=out)
        self._pump(lambda: not self.app.render_job_active)
        info = probe(out)
        self.assertEqual((info.sample_width, info.channels, info.frames), (3, 2, self.app.info.frames))

        # The operation survives a project save/load round trip.
        snapshot = self.app._build_project_snapshot()
        restored = [studio._operation_from_dict(item) for item in snapshot.operations]
        self.assertEqual(restored, self.app.operations)


if __name__ == "__main__":
    unittest.main()
