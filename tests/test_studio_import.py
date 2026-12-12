"""Studio opens non-PCM16 audio through the conform step without touching the original."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import studio
from oar.ingest import ConformResult


class _InlineThread:
    def __init__(self, target, daemon=None):
        self.target = target

    def start(self):
        self.target()


class StudioImportTests(unittest.TestCase):
    def bare(self):
        s = studio.Studio.__new__(studio.Studio)
        s.render_job_active = False
        s._import_active = False
        s.status = Mock()
        s.language = Mock(get=Mock(return_value="Português"))
        s.open_wav = Mock(return_value=True)
        s._schedule = lambda callback, *args: callback(*args)
        return s

    def test_native_wav_opens_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 8000, 0, "NONE", ""))
                wav.writeframes(b"\x00\x00" * 10)
            s = self.bare()
            with patch("studio.conform_to_pcm16") as conform:
                self.assertTrue(s.open_audio(path))
            conform.assert_not_called()
            s.open_wav.assert_called_once_with(path.resolve())

    def test_converted_audio_opens_working_copy_and_reports_it(self):
        s = self.bare()
        source, working = Path("/music/show.mp3"), Path("/cache/abc-v1.wav")
        result = ConformResult(source=source, working=working, method="ffmpeg",
                               source_format="mp3 48000 Hz 2 ch", gain_db=-1.2,
                               warnings=("Decoded audio peaked at +1.10 dBFS; attenuated by 1.20 dB to avoid clipping.",))
        with patch("studio.is_native_pcm16", return_value=False), \
             patch("studio.conform_to_pcm16", return_value=result), \
             patch("studio.threading.Thread", _InlineThread):
            self.assertTrue(s.open_audio(source))
        s.open_wav.assert_called_once_with(working)
        self.assertFalse(s._import_active)
        message = s.status.set.call_args.args[0]
        self.assertIn("show.mp3", message)
        self.assertIn("attenuated", message)

    def test_failed_conversion_shows_error_and_unlocks(self):
        s = self.bare()
        with patch("studio.is_native_pcm16", return_value=False), \
             patch("studio.conform_to_pcm16", side_effect=ValueError("needs FFmpeg")), \
             patch("studio.threading.Thread", _InlineThread), \
             patch("studio.messagebox.showerror") as showerror:
            s.open_audio(Path("/music/x.flac"))
        showerror.assert_called_once()
        s.open_wav.assert_not_called()
        self.assertFalse(s._import_active)

    def test_busy_studio_refuses_a_second_import(self):
        s = self.bare()
        s._import_active = True
        with patch("studio.conform_to_pcm16") as conform:
            self.assertFalse(s.open_audio(Path("/music/x.flac")))
        conform.assert_not_called()


if __name__ == "__main__":
    unittest.main()
