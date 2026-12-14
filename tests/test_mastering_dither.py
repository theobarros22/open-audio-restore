"""TPDF dither on bit-depth reduction: on only when losing bits, silence kept, deterministic."""
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from oar.mastering.dither import TpdfDither, lsb_in_engine_units, make_dither
from oar.render import RenderRequest, SpectralGainOp, render
from oar.spectral import StftConfig
from oar.timeline import FrequencyBand, SampleSpan

RATE = 48000
CFG = StftConfig(fft_size=1024, hop_size=256)


def write24(path, ints):
    raw = np.asarray(ints, dtype="<i4").reshape(-1, 1).view(np.uint8)[:, :3].tobytes()
    with wave.open(str(path), "wb") as w:
        w.setparams((ints.shape[1], 3, RATE, 0, "NONE", ""))
        w.writeframes(raw)
    return path


def read16(path):
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, w.getnchannels())


class DitherUnitTest(unittest.TestCase):
    def test_only_when_reducing_depth(self):
        self.assertIsNone(make_dither("auto", 2, 2))
        self.assertIsNone(make_dither("auto", 3, 3))
        self.assertIsNone(make_dither("auto", 2, 3))
        self.assertIsNone(make_dither("off", 3, 2))
        self.assertIsInstance(make_dither("auto", 3, 2), TpdfDither)
        self.assertIsInstance(make_dither("auto", 4, 3), TpdfDither)
        with self.assertRaises(ValueError):
            make_dither("shaped", 3, 2)

    def test_tpdf_statistics(self):
        d = TpdfDither(2, seed=1)
        noise = d.apply(np.full((200000, 1), 5.25)) - 5.25
        self.assertLessEqual(float(np.max(np.abs(noise))), 1.0)
        self.assertAlmostEqual(float(np.mean(noise)), 0.0, delta=0.01)
        self.assertAlmostEqual(float(np.var(noise)), 1 / 6, delta=0.005)  # TPDF +-1 LSB variance
        self.assertEqual(lsb_in_engine_units(3), 1 / 256)

    def test_silent_frames_untouched_and_block_invariant(self):
        x = np.zeros((1000, 2))
        x[300:700, 0] = 0.4
        a = TpdfDither(2, seed=9).apply(x)
        self.assertTrue(np.all(a[:300] == 0.0) and np.all(a[700:] == 0.0))
        self.assertTrue(np.all(a[300:700, 1] != 0.0))  # a frame is silent only if every channel is
        d = TpdfDither(2, seed=9)
        b = np.concatenate([d.apply(x[:123]), d.apply(x[123:777]), d.apply(x[777:])])
        np.testing.assert_array_equal(a, b)


class DitherRenderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        n = RATE * 2
        t = np.arange(n) / RATE
        # 1 kHz tone at 0.4 LSB of 16-bit (about -104 dBFS): below 16-bit resolution.
        tone = np.rint(0.4 * 256 * np.sin(2 * np.pi * 1000 * t)).astype(np.int64)
        tone[: RATE // 4] = 0  # leading digital silence
        tone[-RATE // 4:] = 0  # trailing digital silence
        self.tone = tone
        self.src = write24(self.root / "quiet24.wav", np.stack([tone, tone], axis=1))

    def _export(self, name, **kwargs):
        out = self.root / f"{name}.wav"
        render(RenderRequest(source=self.src, outputs=("treated",), output_paths={"treated": out},
                             config=CFG, sample_width=2, **kwargs))
        return out

    def test_low_level_tone_survives_with_dither_and_vanishes_without(self):
        plain = read16(self._export("plain", dither="off"))
        dithered = read16(self._export("dith"))
        self.assertEqual(int(np.count_nonzero(plain)), 0)  # truncation distortion: the tone is gone
        middle = slice(RATE // 4, -RATE // 4)
        ref = self.tone[middle] / 256.0
        y = dithered[middle, 0].astype(float)
        gain = float(np.dot(y, ref) / np.dot(ref, ref))
        self.assertAlmostEqual(gain, 1.0, delta=0.1)  # the tone is preserved on average
        # Digital silence stays digital silence.
        self.assertTrue(np.all(dithered[: RATE // 4] == 0) and np.all(dithered[-RATE // 4:] == 0))

    def test_deterministic_and_same_for_stream_and_memory_paths(self):
        a = self._export("a").read_bytes()
        b = self._export("b").read_bytes()
        self.assertEqual(a, b)
        op = SpectralGainOp(span=SampleSpan(0, 10), band=FrequencyBand(20000, 21000), gain_db=-1.0)
        mem = self.root / "mem.wav"
        stream = self.root / "stream.wav"
        render(RenderRequest(source=self.src, operations=(op,), output_paths={"treated": mem},
                             config=CFG, sample_width=2))
        render(RenderRequest(source=self.src, operations=(op,), output_paths={"treated": stream},
                             config=CFG, sample_width=2, max_working_bytes=3_000_000, block_frames=4096))
        np.testing.assert_array_equal(read16(mem), read16(stream))

    def test_same_depth_export_is_untouched(self):
        out = self.root / "same.wav"
        render(RenderRequest(source=self.src, outputs=("treated",), output_paths={"treated": out}, config=CFG))
        self.assertEqual(out.read_bytes()[44:], self.src.read_bytes()[44:])

    def test_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            RenderRequest(source=self.src, dither="noise-shaped")


if __name__ == "__main__":
    unittest.main()
