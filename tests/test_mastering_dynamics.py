"""De-esser and true-peak limiter: ceiling held, transparency, chunk invariance, CLI."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

from oar.mastering.chain import run_chain
from oar.mastering.dynamics import Deesser, DeesserSettings, LimiterSettings, TruePeakLimiter, bandpass_fir
from oar.mastering.loudness import measure_samples

ROOT = Path(__file__).resolve().parents[1]


def run(processors, x, block=65536):
    blocks = [x[i:i + block] for i in range(0, len(x), block)]
    pairs = list(run_chain(blocks, processors, x.shape[1]))
    dry = np.concatenate([p[0] for p in pairs])
    wet = np.concatenate([p[1] for p in pairs])
    np.testing.assert_array_equal(dry, x)  # the chain hides latency and loses nothing
    return wet


def hot_material(fs, seconds=6, channels=2, seed=0):
    rng = np.random.default_rng(seed)
    n = fs * seconds
    t = np.arange(n) / fs
    base = rng.standard_normal((n, 1)) * 0.25
    x = np.repeat(base, channels, axis=1) + rng.standard_normal((n, channels)) * 0.05
    bursts = (np.sin(2 * np.pi * 0.7 * t) > 0.8)[:, None]
    x += 0.7 * np.sin(2 * np.pi * (fs / 4.3) * t + 0.4)[:, None] * bursts  # intersample overs
    x[fs:fs + 10] += 0.9  # a click
    return x


def sibilant_voice(fs, seconds=4, seed=1):
    rng = np.random.default_rng(seed)
    n = fs * seconds
    t = np.arange(n) / fs
    voice = 0.2 * np.sin(2 * np.pi * 160 * t) + 0.08 * np.sin(2 * np.pi * 480 * t)
    noise = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) *
                         ((np.fft.rfftfreq(n, 1 / fs) > 5500) & (np.fft.rfftfreq(n, 1 / fs) < 8500)), n)
    noise = noise / np.std(noise) * 0.15
    gate = ((t % 1.0) > 0.6) & ((t % 1.0) < 0.8)  # 200 ms "s" every second
    x = voice + noise * gate
    return np.stack([x, x], axis=1), gate


class LimiterTest(unittest.TestCase):
    def test_true_peak_never_exceeds_ceiling(self):
        for fs, channels in ((48000, 2), (44100, 2), (44100, 1), (96000, 2)):
            x = hot_material(fs, channels=channels)
            for ceiling in (-1.0, -0.3):
                y = run([TruePeakLimiter(fs, channels, LimiterSettings(ceiling_dbtp=ceiling, input_gain_db=12))], x)
                tp = measure_samples(y, fs).true_peak_dbtp
                self.assertLessEqual(tp, ceiling + 0.05, (fs, channels, ceiling, tp))
                self.assertGreater(tp, ceiling - 0.6, "limiter should not over-limit")

    def test_ceiling_holds_for_ideal_reconstruction(self):
        # Periodic band-limited noise: its exact true peak is the 32x FFT interpolation.
        fs, n = 48000, 1 << 16
        rng = np.random.default_rng(4)
        spec = np.fft.rfft(rng.standard_normal((n, 2)), axis=0)
        spec[np.fft.rfftfreq(n) > 0.45] = 0
        x = np.fft.irfft(spec, n, axis=0)
        x = x / np.abs(x).max()
        y = run([TruePeakLimiter(fs, 2, LimiterSettings(ceiling_dbtp=-1.0, input_gain_db=8))], x)
        # Score the middle, away from the non-periodic edges the limiter creates.
        mid = y[n // 4: 3 * n // 4]
        k = 16
        up = np.fft.irfft(np.fft.rfft(mid, axis=0), len(mid) * k, axis=0) * k
        core = up[len(up) // 8: -len(up) // 8]
        self.assertLessEqual(20 * np.log10(np.abs(core).max()), -0.95)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_ceiling_holds_for_ffmpeg_on_music_like_spectrum(self):
        import re
        fs = 44100
        n = fs * 20
        rng = np.random.default_rng(5)
        spec = np.fft.rfft(rng.standard_normal((n, 2)), axis=0)
        spec /= np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / fs), 30))[:, None]  # pink
        x = np.fft.irfft(spec, n, axis=0)
        x = x / np.abs(x).max()
        y = run([TruePeakLimiter(fs, 2, LimiterSettings(ceiling_dbtp=-1.0, input_gain_db=10))], x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lim.wav"
            q = np.rint(y * (2 ** 23 - 1)).astype("<i4")
            with wave.open(str(path), "wb") as w:
                w.setparams((2, 3, fs, 0, "NONE", ""))
                w.writeframes(q.reshape(-1, 1).view(np.uint8)[:, :3].tobytes())
            log = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-af",
                                  "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
        peak = float(re.search(r"Peak:\s+(-?[\d.]+)", log[log.rfind("Summary"):]).group(1))
        self.assertLessEqual(peak, -0.95)

    def test_below_ceiling_is_bit_transparent(self):
        fs = 48000
        t = np.arange(fs * 3) / fs
        x = np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
        y = run([TruePeakLimiter(fs, 2)], x)
        np.testing.assert_array_equal(y, x)

    def test_chunk_size_invariant(self):
        fs = 48000
        x = hot_material(fs, seconds=4)
        a = run([TruePeakLimiter(fs, 2, LimiterSettings(input_gain_db=9))], x, block=65536)
        b = run([TruePeakLimiter(fs, 2, LimiterSettings(input_gain_db=9))], x, block=3333)
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_release_recovers(self):
        fs = 48000
        x = np.full((fs * 2, 1), 0.1)
        x[fs // 2] = 1.0  # single full-scale spike
        lim = TruePeakLimiter(fs, 1, LimiterSettings(ceiling_dbtp=-6, release_ms=100))
        y = run([lim], x)
        gain = y[:, 0] / x[:, 0]
        self.assertLess(gain[fs // 2], 0.51)
        # 100 ms per 6 dB: a ~6 dB dip is back within 0.1 dB after ~0.2 s.
        self.assertGreater(gain[fs // 2 + int(0.2 * fs)], 10 ** (-0.1 / 20))

    def test_settings_validation(self):
        for bad in (LimiterSettings(ceiling_dbtp=1), LimiterSettings(lookahead_ms=0.1),
                    LimiterSettings(release_ms=0), LimiterSettings(input_gain_db=40)):
            with self.assertRaises(ValueError):
                bad.validate()


class DeesserTest(unittest.TestCase):
    def test_reduces_sibilance_only(self):
        fs = 48000
        x, gate = sibilant_voice(fs)
        y = run([Deesser(fs, 2, DeesserSettings(threshold_db=-30, max_reduction_db=10))], x)
        band = bandpass_fir(fs, 5000, 10000, 193)

        def band_db(sig, mask):
            filtered = np.convolve(sig[:, 0], band, mode="same")
            return 10 * np.log10(np.mean(filtered[mask] ** 2))

        sib = gate.copy()
        sib[: len(sib) // 4] = False  # skip the first burst (attack settling)
        reduction = band_db(x, sib) - band_db(y, sib)
        self.assertGreater(reduction, 5.0)
        self.assertLess(reduction, 10.5)
        # The voice below the band is untouched: compare the low band.
        low = np.fft.rfftfreq(len(x), 1 / fs) < 3000
        diff = np.fft.rfft(y[:, 0] - x[:, 0]) * low
        ref = np.fft.rfft(x[:, 0]) * low
        self.assertLess(20 * np.log10(np.linalg.norm(diff) / np.linalg.norm(ref)), -50)

    def test_below_threshold_is_bit_transparent(self):
        fs = 48000
        x, _ = sibilant_voice(fs)
        y = run([Deesser(fs, 2, DeesserSettings(threshold_db=-5))], x)
        np.testing.assert_array_equal(y, x)

    def test_chunk_size_invariant(self):
        fs = 44100
        x, _ = sibilant_voice(fs)
        a = run([Deesser(fs, 2)], x, block=65536)
        b = run([Deesser(fs, 2)], x, block=1000)
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_settings_validation(self):
        with self.assertRaises(ValueError):
            Deesser(16000, 1, DeesserSettings(low_hz=7500, high_hz=9000))
        with self.assertRaises(ValueError):
            Deesser(48000, 1, DeesserSettings(ratio=1))


class ProcessCliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="oar-dyn-"))
        fs = 48000
        x = hot_material(fs, seconds=6) * 0.3
        voice, _ = sibilant_voice(fs, seconds=6)
        x = x + voice
        q = np.rint(np.clip(x, -1, 1 - 2 ** -23) * 2 ** 23).astype("<i4")
        self.src = self.tmp / "mix.wav"
        with wave.open(str(self.src), "wb") as w:
            w.setparams((2, 3, fs, 0, "NONE", ""))
            w.writeframes(q.reshape(-1, 1).view(np.uint8)[:, :3].tobytes())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def cli(self, *args, check=True):
        return subprocess.run([sys.executable, str(ROOT / "master.py"), *map(str, args)],
                              capture_output=True, text=True, check=check)

    def test_target_limit_dither(self):
        before = self.src.read_bytes()
        out = self.tmp / "master.wav"
        res = self.tmp / "removed.wav"
        data = json.loads(self.cli("process", self.src, out, "--deess", "--target", "-14", "--ceiling", "-1",
                                   "--bits", "16", "--residual", res, "--json").stdout)
        self.assertEqual(data["bits"], 16)
        self.assertTrue(data["dithered"])
        self.assertLessEqual(data["after"]["true_peak_dbtp"], -0.95)
        self.assertLessEqual(abs(data["after"]["integrated_lufs"] - -14.0), 0.3)
        self.assertGreaterEqual(data["passes"], 1)
        self.assertTrue(res.is_file())
        with wave.open(str(out), "rb") as w:
            self.assertEqual((w.getsampwidth(), w.getnchannels()), (2, 2))
        self.assertEqual(self.src.read_bytes(), before)
        again = self.cli("process", self.src, out, "--limit", check=False)
        self.assertEqual(again.returncode, 1)  # never overwrites
        self.assertIn("exists", again.stderr)

    def test_nothing_to_do(self):
        result = self.cli("process", self.src, self.tmp / "x.wav", check=False)
        self.assertEqual(result.returncode, 1)
        self.assertFalse((self.tmp / "x.wav").exists())


if __name__ == "__main__":
    unittest.main()
