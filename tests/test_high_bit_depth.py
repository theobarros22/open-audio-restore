"""24/32-bit PCM sources are edited and exported at their own bit depth."""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from oar.audio_io import probe, read_blocks
from oar.profile import learn_profile
from oar.render import ProfileDenoiseOp, RenderRequest, SpectralGainOp, render
from oar.spectral import StftConfig, analyze_tile
from oar.timeline import FrequencyBand, SampleSpan

RATE = 8000
FRAMES = 4000
CFG = StftConfig(fft_size=256, hop_size=64)


def _signal(seed: int) -> list[tuple[int, int]]:
    """24-bit stereo test signal with meaningful content below the 16-bit LSB."""
    rng = random.Random(seed)
    out = []
    for i in range(FRAMES):
        left = round(1_500_000 * math.sin(2 * math.pi * 440 * i / RATE) + rng.gauss(0, 60_000))
        right = round(900_000 * math.sin(2 * math.pi * 1250 * i / RATE) + rng.gauss(0, 90_000)) + rng.randrange(256)
        out.append((left, right))
    return out


def _write(path: Path, frames: list[tuple[int, int]], width: int) -> Path:
    shift = 24 - 8 * width if width < 3 else 0
    scale = 1 << (8 * width - 24) if width > 3 else 1
    raw = bytearray()
    for pair in frames:
        for value in pair:
            value = (value >> shift) if shift else value * scale
            raw += int(value).to_bytes(width, "little", signed=True)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, width, RATE, 0, "NONE", ""))
        wav.writeframes(bytes(raw))
    return path


def _read(path: Path) -> tuple[int, list[list[int]]]:
    with wave.open(str(path), "rb") as wav:
        width, channels = wav.getsampwidth(), wav.getnchannels()
        raw = wav.readframes(wav.getnframes())
    values = [int.from_bytes(raw[i:i + width], "little", signed=True) for i in range(0, len(raw), width)]
    return width, [values[c::channels] for c in range(channels)]


class HighBitDepthTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.frames = _signal(11)
        self.src24 = _write(self.root / "src24.wav", self.frames, 3)
        self.src16 = _write(self.root / "src16.wav", self.frames, 2)

    def _render(self, source, name, ops=(), profiles=None, **kwargs):
        paths = {"treated": self.root / f"{name}-t.wav", "residual": self.root / f"{name}-r.wav"}
        result = render(RenderRequest(source=source, operations=ops, outputs=("treated", "residual"),
                                      output_paths=paths, profiles=profiles, config=CFG, **kwargs))
        return result, _read(paths["treated"]), _read(paths["residual"])

    def test_probe_and_blocks_keep_full_precision(self):
        info = probe(self.src24)
        self.assertEqual((info.sample_width, info.channels, info.frames), (3, 2, FRAMES))
        block = next(iter(read_blocks(self.src24, block_frames=10)))
        self.assertEqual(len(block.raw), 10 * 2 * 3)
        self.assertEqual(len(block.pcm16), 10 * 2 * 2)
        first = int.from_bytes(block.raw[:3], "little", signed=True)
        self.assertEqual(first, self.frames[0][0])

    def test_identity_export_is_bit_exact_at_24_bit(self):
        for channels in (None, (1,)):
            with self.subTest(channels=channels):
                name = f"identity-{channels}"
                _, (width, treated), (_, residual) = self._render(self.src24, name, channels=channels)
                self.assertEqual(width, 3)
                picked = (0, 1) if channels is None else channels
                for out_c, src_c in enumerate(picked):
                    self.assertEqual(treated[out_c], [f[src_c] for f in self.frames])
                    self.assertEqual(set(residual[out_c]), {0})

    def test_stft_path_preserves_24_bit_detail(self):
        far_gain = SpectralGainOp(span=SampleSpan(0, 50), band=FrequencyBand(3000.0, 3500.0), gain_db=-3.0)
        span = SampleSpan(1000, 3500)
        for budget, label in ((512 * 1024 * 1024, "memory"), (1024 * 1024 + 400_000, "streaming")):
            with self.subTest(path=label):
                _, (width, treated), _ = self._render(self.src24, f"far-{label}", ops=(far_gain,), span=span,
                                                      max_working_bytes=budget, block_frames=512)
                self.assertEqual(width, 3)
                for c in (0, 1):
                    want = [f[c] for f in self.frames[span.start_frame:span.end_frame]]
                    self.assertLessEqual(max(abs(a - b) for a, b in zip(treated[c], want)), 1)

    def test_denoise_at_24_bit_matches_16_bit_and_keeps_low_bits(self):
        p24 = learn_profile(self.src24, SampleSpan(0, 1500), config=CFG, profile_id="p")
        p16 = learn_profile(self.src16, SampleSpan(0, 1500), config=CFG, profile_id="p")
        for a, b in zip(p24.power_bins[0], p16.power_bins[0]):
            self.assertAlmostEqual(a, b, delta=max(abs(b) * 1e-3, 1e-3 * max(p16.power_bins[0])))
        op = (ProfileDenoiseOp(profile_id="p", limit_db=12.0),)
        _, (w24, t24), _ = self._render(self.src24, "dn24", op, {"p": p24})
        _, (w16, t16), _ = self._render(self.src16, "dn16", op, {"p": p16})
        self.assertEqual((w24, w16), (3, 2))
        for c in (0, 1):
            close = sum(abs(a / 256 - b) <= 1.5 for a, b in zip(t24[c], t16[c]))
            self.assertGreater(close, 0.99 * FRAMES)
            self.assertTrue(any(v % 256 for v in t24[c]), "24-bit output lost its low byte")

    def test_preview_render_can_force_16_bit(self):
        _, (width, treated), _ = self._render(self.src24, "preview", sample_width=2)
        self.assertEqual(width, 2)
        want = [round(f[0] / 256) for f in self.frames]
        self.assertLessEqual(max(abs(a - b) for a, b in zip(treated[0], want)), 1)

    def test_32_bit_identity_round_trip(self):
        src32 = _write(self.root / "src32.wav", self.frames, 4)
        _, (width, treated), _ = self._render(src32, "id32")
        self.assertEqual(width, 4)
        self.assertEqual(treated[1], [f[1] * 256 for f in self.frames])

    def test_spectrogram_tiles_read_24_bit(self):
        for level in (0, 4):  # level 4 uses the direct-seek path (stride > fft_size)
            with self.subTest(level=level):
                t24 = analyze_tile(self.src24, 0, SampleSpan(0, FRAMES), CFG, level=level)
                t16 = analyze_tile(self.src16, 0, SampleSpan(0, FRAMES), CFG, level=level)
                self.assertEqual(t24.columns, t16.columns)
                diffs = [abs(a - b) for a, b in zip(t24.db_u8, t16.db_u8)]
                self.assertLessEqual(sum(d > 2 for d in diffs), len(diffs) // 100)

    def test_generic_voice_runner_refuses_deeper_sources(self):
        # Injected (generic) runners still work on 16-bit lists; the native
        # DeepFilterNet3 path handles 24/32-bit and is covered in test_deepfilternet3.
        from oar.backends import voice
        adapter = voice.VoiceModelAdapter(
            voice.VOICE_MODEL_MANIFESTS["deepfilternet3-cpu"], runner=lambda s, r, p: s
        )
        with self.assertRaisesRegex(ValueError, "16-bit"):
            adapter.process(self.src24)


if __name__ == "__main__":
    unittest.main()
