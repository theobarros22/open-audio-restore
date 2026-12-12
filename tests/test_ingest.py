"""Conforming 24/32-bit WAV and compressed formats into the 16-bit working copy."""
from __future__ import annotations

from array import array
import hashlib
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oar.audio_io import probe  # noqa: E402
from oar.ingest import (  # noqa: E402
    ConformCancelled,
    conform_to_pcm16,
    is_native_pcm16,
)

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
RATE = 48000


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_int_wav(path: Path, width: int, channels: int, frames: int) -> list[int]:
    """Write a deterministic integer PCM WAV and return the expected 16-bit samples."""
    full_scale = 1 << (8 * width - 1)
    raw = bytearray()
    expected = []
    for i in range(frames):
        for ch in range(channels):
            value = int((0.6 if ch == 0 else -0.4) * (full_scale - 1) * math.sin(2 * math.pi * 440 * i / RATE))
            value += 37 * (ch + 1)  # low bits that a 16-bit copy must drop
            raw += value.to_bytes(width, "little", signed=True)
            expected.append(value >> (8 * width - 16))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(RATE)
        wav.writeframes(bytes(raw))
    return expected


def _read_pcm16(path: Path) -> array:
    with wave.open(str(path), "rb") as wav:
        samples = array("h")
        samples.frombytes(wav.readframes(wav.getnframes()))
    return samples


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args], check=True)


class IngestTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.cache = self.root / "cache"


class StdlibConformTests(IngestTestCase):
    def test_native_pcm16_is_used_in_place(self):
        source = self.root / "native.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setparams((2, 2, RATE, 0, "NONE", ""))
            wav.writeframes(b"\x01\x00\x02\x00" * 100)
        result = conform_to_pcm16(source, self.cache)
        self.assertEqual(result.working, source.resolve())
        self.assertFalse(result.converted)
        self.assertFalse(self.cache.exists())

    def test_pcm24_and_pcm32_keep_the_16_most_significant_bits_without_ffmpeg(self):
        for width in (3, 4):
            with self.subTest(width=width), patch("oar.ingest.shutil.which", return_value=None):
                source = self.root / f"in{width}.wav"
                expected = _write_int_wav(source, width, 2, 4800)
                before = _sha(source)
                self.assertFalse(is_native_pcm16(source))
                result = conform_to_pcm16(source, self.cache)
                self.assertEqual(result.method, "pcm-reduce")
                self.assertEqual(result.source_format, f"PCM{width * 8} WAV {RATE} Hz 2 ch")
                self.assertEqual(list(_read_pcm16(result.working)), expected)
                info = probe(result.working)
                self.assertEqual((info.channels, info.rate_hz, info.frames), (2, RATE, 4800))
                self.assertEqual(_sha(source), before, "the original must never change")
                self.assertTrue(result.working.is_relative_to(self.cache))

    def test_second_open_reuses_the_cached_copy(self):
        source = self.root / "in.wav"
        _write_int_wav(source, 3, 1, 2000)
        first = conform_to_pcm16(source, self.cache)
        stamp = first.working.stat().st_mtime_ns
        second = conform_to_pcm16(source, self.cache)
        self.assertTrue(second.cached)
        self.assertEqual(second.working, first.working)
        self.assertEqual(second.working.stat().st_mtime_ns, stamp)
        self.assertEqual(second.source_format, first.source_format)

    def test_damaged_cache_entry_is_never_overwritten(self):
        source = self.root / "in.wav"
        _write_int_wav(source, 3, 1, 2000)
        first = conform_to_pcm16(source, self.cache)
        first.working.write_bytes(b"not a wav")
        with self.assertRaisesRegex(ValueError, "damaged working copy"):
            conform_to_pcm16(source, self.cache)
        self.assertEqual(first.working.read_bytes(), b"not a wav")

    def test_more_than_two_channels_is_refused(self):
        source = self.root / "multi.wav"
        _write_int_wav(source, 3, 4, 100)
        with self.assertRaisesRegex(ValueError, "4 channels"):
            conform_to_pcm16(source, self.cache)

    def test_cancel_leaves_no_files(self):
        source = self.root / "in.wav"
        _write_int_wav(source, 3, 2, 2000)
        calls = iter([False, False, True])
        with self.assertRaises(ConformCancelled):
            conform_to_pcm16(source, self.cache, is_cancelled=lambda: next(calls, True))
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_formats_needing_ffmpeg_explain_when_it_is_missing(self):
        source = self.root / "song.flac"
        source.write_bytes(b"fLaC" + b"\x00" * 64)
        with patch("oar.ingest.shutil.which", return_value=None):
            with self.assertRaisesRegex(ValueError, "FFmpeg"):
                conform_to_pcm16(source, self.cache)
        self.assertEqual([p for p in self.cache.iterdir()], [])

    def test_missing_source_is_refused(self):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            conform_to_pcm16(self.root / "nope.mp3", self.cache)


@unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe are required")
class FfmpegConformTests(IngestTestCase):
    def _tone(self, name: str, codec: list[str], volume_db: float = -6.0, seconds: float = 2.0) -> Path:
        path = self.root / name
        _ffmpeg("-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}:sample_rate={RATE}",
                "-af", f"volume={volume_db}dB", "-ac", "2", *codec, str(path))
        return path

    def test_compressed_and_float_formats_open_as_pcm16(self):
        cases = {
            "float.wav": ["-c:a", "pcm_f32le"],
            "lossless.flac": ["-c:a", "flac"],
            "lossy.mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
            "lossy.m4a": ["-c:a", "aac", "-b:a", "192k"],
        }
        for name, codec in cases.items():
            with self.subTest(name=name):
                source = self._tone(name, codec)
                before = _sha(source)
                result = conform_to_pcm16(source, self.cache)
                self.assertEqual(result.method, "ffmpeg")
                info = probe(result.working)
                self.assertEqual((info.channels, info.rate_hz), (2, RATE))
                # Lossy decoders may pad by up to one codec frame.
                self.assertAlmostEqual(info.frames / RATE, 2.0, delta=0.05)
                self.assertEqual(result.gain_db, 0.0)
                self.assertEqual(_sha(source), before)

    def test_float_overs_are_attenuated_instead_of_clipped(self):
        source = self._tone("hot.wav", ["-c:a", "pcm_f32le"], volume_db=24.0)  # decoded peak is above 0 dBFS
        result = conform_to_pcm16(source, self.cache)
        self.assertLess(result.gain_db, -1.0)
        self.assertTrue(result.warnings and "attenuated" in result.warnings[0])
        samples = _read_pcm16(result.working)
        peak = max(abs(v) for v in samples)
        self.assertLess(peak, 32767)
        self.assertGreater(peak, 32767 * 10 ** (-0.5 / 20))
        cached = conform_to_pcm16(source, self.cache)
        self.assertTrue(cached.cached)
        self.assertEqual(cached.warnings, result.warnings)

    def test_non_audio_file_is_refused_without_leftovers(self):
        source = self.root / "notes.mp3"
        source.write_text("just text", encoding="utf-8")
        with self.assertRaises(ValueError):
            conform_to_pcm16(source, self.cache)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_playlist_formats_are_not_followed(self):
        target = self._tone("real.wav", ["-c:a", "pcm_f32le"])
        playlist = self.root / "list.mp3"
        playlist.write_text(f"ffconcat version 1.0\nfile '{target}'\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            conform_to_pcm16(playlist, self.cache)


if __name__ == "__main__":
    unittest.main()
