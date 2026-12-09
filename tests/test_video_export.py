"""Synthetic integration tests for the Studio's MP4 delivery path."""
import hashlib
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from oar.render import RenderCancelled
from oar.video_export import _correlate, export_mp4


class TimingTests(unittest.TestCase):
    def test_periodic_tone_is_ambiguous(self):
        from array import array

        tone = array("f", (math.sin(math.tau * i / 24) for i in range(12000)))
        self.assertIsNone(_correlate(tone, tone))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
class VideoExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        available = cls.run_ffmpeg("-encoders")
        cls.picture_encoder = "libx264" if b" libx264 " in available else "mpeg4"

    def setUp(self):
        root = Path("test-output")
        root.mkdir(exist_ok=True)
        work = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.wav = self.root / "master sintético.wav"
        self.video = self.root / "base.mp4"
        self.output = self.root / "entrega.mp4"
        noise = random.Random(42)
        self.samples = [int((.61 * math.sin(i * math.tau * 973 / 48000)
                             + .37 * noise.uniform(-1, 1)) * 8388607)
                        for i in range(3 * 48000)]
        self.write_wav(self.wav, self.samples)
        self.run_ffmpeg("-f", "lavfi", "-i", "testsrc2=size=128x72:rate=25:duration=3",
                        "-i", str(self.wav), "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", self.picture_encoder, "-bf", "2", "-c:a", "aac", "-movie_timescale", "48000", str(self.video))

    @staticmethod
    def run_ffmpeg(*args):
        return subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *args],
                              check=True, capture_output=True).stdout

    @staticmethod
    def write_wav(path, samples):
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 3, 48000, 0, "NONE", ""))
            wav.writeframes(b"".join(sample.to_bytes(3, "little", signed=True) for sample in samples))

    def video_packets(self, path):
        return self.run_ffmpeg("-i", str(path), "-map", "0:v:0", "-c:v", "copy",
                               "-f", "framehash", "-hash", "sha256", "-")

    def test_exports_original_video_packets_and_verified_aac(self):
        originals = {p: hashlib.sha256(p.read_bytes()).digest() for p in (self.wav, self.video)}
        result = export_mp4(self.video, self.wav, self.output)
        self.assertEqual(self.video_packets(self.video), self.video_packets(self.output))
        self.assertEqual(result.video_frames, 75)
        self.assertLessEqual(result.true_peak_dbtp, -1.0)
        self.assertLessEqual(result.output_sync.max_lag_ms, 2.0)
        self.assertEqual(result.output_sync.windows, 3)
        self.assertIsNotNone(result.source_sync)
        self.assertGreater(result.encode_attempts, 1, "fixture must exercise AAC peak correction")
        report = subprocess.run(["ffmpeg", "-nostdin", "-i", str(self.output), "-map", "0:a:0",
                                 "-af", "ebur128=peak=true", "-f", "null", "-"],
                                check=True, capture_output=True, text=True).stderr
        self.assertRegex(report, r"True peak:\s+Peak:\s+-[1-9]\d*\.\d dBFS")
        self.assertEqual({p: hashlib.sha256(p.read_bytes()).digest() for p in originals}, originals)

    def test_rejects_wav_shifted_against_original_video_audio(self):
        delayed = self.root / "delayed.wav"
        shift = 4800
        self.write_wav(delayed, [0] * shift + self.samples[:-shift])
        with self.assertRaisesRegex(ValueError, "sync"):
            export_mp4(self.video, delayed, self.output)
        self.assertFalse(self.output.exists())

    def test_existing_file_and_cancel_never_publish(self):
        self.output.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            export_mp4(self.video, self.wav, self.output)
        self.assertEqual(self.output.read_bytes(), b"keep")
        self.output.unlink()
        with self.assertRaises(RenderCancelled):
            export_mp4(self.video, self.wav, self.output, is_cancelled=lambda: True)
        self.assertFalse(self.output.exists())

    def test_verifies_export_when_base_has_no_reference_audio(self):
        picture_only = self.root / "picture.mp4"
        self.run_ffmpeg("-i", str(self.video), "-map", "0:v:0", "-c:v", "copy", str(picture_only))
        result = export_mp4(picture_only, self.wav, self.output)
        self.assertIsNone(result.source_sync)
        self.assertGreater(result.output_sync.windows, 0)
        self.assertEqual(self.video_packets(picture_only), self.video_packets(self.output))

    def test_cancel_after_mux_removes_unverified_output(self):
        self.stage = ""

        def stage_changed(stage):
            self.stage = stage

        with self.assertRaises(RenderCancelled):
            export_mp4(self.video, self.wav, self.output, on_stage=stage_changed,
                       is_cancelled=lambda: self.stage == "verify")
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".oar-mp4-*")), [])

    @unittest.skipUnless(sys.platform == "win32", "Windows Studio requires winsound")
    def test_studio_button_exports_a_24_bit_master(self):
        import tkinter as tk
        from studio import Studio

        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        app = Studio(root, self.root)
        for language, label in (("English", "Export MP4"), ("简体中文", "导出 MP4"),
                                ("Português", "Exportar MP4")):
            app.language.set(language)
            self.assertEqual(app.export_mp4_button.cget("text"), label)

        def stop_when_finished():
            if app.render_job_active:
                root.after(25, stop_when_finished)
            else:
                root.quit()

        with patch("studio.filedialog.askopenfilename", side_effect=(str(self.video), str(self.wav))), \
             patch("studio.filedialog.asksaveasfilename", return_value=str(self.output)):
            app.export_mp4_button.invoke()
            self.assertTrue(app.render_job_active)
            self.assertTrue(app.export_mp4_button.instate(["disabled"]))
            root.after(25, stop_when_finished)
            timeout = root.after(30000, root.quit)
            root.mainloop()
            root.after_cancel(timeout)
        self.assertFalse(app.render_job_active)
        self.assertTrue(self.output.is_file(), app.status.get())
        self.assertIn("75 quadros preservados", app.status.get())
