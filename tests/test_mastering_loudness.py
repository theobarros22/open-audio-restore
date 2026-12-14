"""BS.1770-4 / EBU R128 meter: EBU Tech 3341/3342 cases and cross-checks.

The official EBU test WAVs are not downloaded here; the cases are synthesized
from their published definitions (1 kHz stereo sines at stated dBFS and
durations). Tolerances are the EBU ones: +-0.1 LU for loudness, +-1 LU for
LRA, +0.2/-0.4 dB for true peak.
"""
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

from oar.mastering.loudness import (
    LoudnessMeter, k_weighting_biquads, measure_file, measure_samples,
)

ROOT = Path(__file__).resolve().parents[1]
FS = 48000


def sine(dbfs, seconds, freq=1000.0, phase=0.0, fs=FS):
    t = np.arange(int(round(seconds * fs))) / fs
    return 10 ** (dbfs / 20) * np.sin(2 * np.pi * freq * t + phase)


def stereo(*parts):
    x = np.concatenate(parts)
    return np.stack([x, x], axis=1)


def faded(x, fs=FS, seconds=0.01):
    n = int(seconds * fs)
    ramp = np.hanning(2 * n)
    y = x.copy()
    y[:n] *= ramp[:n]
    y[-n:] *= ramp[n:]
    return y


def write_wav(path, x, fs, width):
    scale = 2 ** (8 * width - 1)
    q = np.clip(np.rint(x * scale), -scale, scale - 1).astype("<i4")
    if width == 2:
        raw = q.astype("<i2").tobytes()
    elif width == 3:
        raw = q.reshape(-1, 1).view(np.uint8)[:, :3].tobytes()
    else:
        raw = q.tobytes()
    with wave.open(str(path), "wb") as w:
        w.setparams((x.shape[1], width, fs, 0, "NONE", ""))
        w.writeframes(raw)


class KWeightingTest(unittest.TestCase):
    def test_48k_coefficients_match_bs1770_table(self):
        (b1, a1), (b2, a2) = k_weighting_biquads(48000)
        np.testing.assert_allclose(b1, [1.53512485958697, -2.69169618940638, 1.19839281085285], atol=1e-9)
        np.testing.assert_allclose(a1, [1.0, -1.69065929318241, 0.73248077421585], atol=1e-9)
        np.testing.assert_allclose(b2, [1.0, -2.0, 1.0])
        np.testing.assert_allclose(a2, [1.0, -1.99004745483398, 0.99007225036621], atol=1e-9)


class Ebu3341Test(unittest.TestCase):
    def assertLufs(self, value, expected, tol=0.1):
        self.assertLessEqual(abs(value - expected), tol, f"{value:.3f} vs {expected}")

    def test_case1_and_2_constant_sine(self):
        for level in (-23.0, -33.0):
            r = measure_samples(stereo(sine(level, 20)), FS)
            self.assertLufs(r.integrated_lufs, level)
            self.assertLufs(r.momentary_max_lufs, level)
            self.assertLufs(r.short_term_max_lufs, level)

    def test_case3_relative_gate(self):
        r = measure_samples(stereo(sine(-36, 10), sine(-23, 60), sine(-36, 10)), FS)
        self.assertLufs(r.integrated_lufs, -23.0)

    def test_case4_absolute_and_relative_gate(self):
        r = measure_samples(stereo(sine(-72, 10), sine(-36, 10), sine(-23, 60), sine(-36, 10), sine(-72, 10)), FS)
        self.assertLufs(r.integrated_lufs, -23.0)

    def test_case5_level_steps(self):
        r = measure_samples(stereo(sine(-26, 20), sine(-20, 20.1), sine(-26, 20)), FS)
        self.assertLufs(r.integrated_lufs, -23.0)

    def test_case9_short_term_constant(self):
        cycle = [sine(-20, 1.34), sine(-30, 1.66)]
        r = measure_samples(stereo(*(cycle * 5)), FS)
        # After the first 3 s every short-term window holds one whole cycle.
        steady = r.short_term_lufs
        self.assertGreater(len(steady), 100)
        self.assertLessEqual(float(np.max(np.abs(steady - -23.0))), 0.1)

    def test_true_peak_intersample(self):
        # fs/4 at 45 degrees: samples sit 3 dB below the real peak.
        x = faded(sine(-6, 2, 12000, math.pi / 4))
        r = measure_samples(stereo(x), FS)
        self.assertAlmostEqual(r.sample_peak_dbfs, -9.0, delta=0.05)
        self.assertTrue(-6.4 <= r.true_peak_dbtp <= -5.8, r.true_peak_dbtp)
        for freq, phase in ((8000, math.pi / 6), (12000, 0.0), (16000, 0.3), (19000, 0.7), (997, 1.0)):
            r = measure_samples(stereo(faded(sine(-6, 2, freq, phase))), FS)
            self.assertTrue(-6.4 <= r.true_peak_dbtp <= -5.8, (freq, r.true_peak_dbtp))
        # True peak never reads below the sample peak.
        self.assertGreaterEqual(r.true_peak_dbtp, r.sample_peak_dbfs)


class Ebu3342Test(unittest.TestCase):
    def test_lra_cases_1_to_4(self):
        cases = (
            ((-20, -30), 10.0),
            ((-20, -15), 5.0),
            ((-40, -20), 20.0),
            ((-50, -35, -20, -35, -50), 15.0),
        )
        for levels, expected in cases:
            r = measure_samples(stereo(*(sine(level, 20) for level in levels)), FS)
            self.assertLessEqual(abs(r.loudness_range_lu - expected), 1.0, (levels, r.loudness_range_lu))


class MeterBehaviourTest(unittest.TestCase):
    def test_block_size_does_not_change_result(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((FS * 6, 2)) * 0.05
        a = measure_samples(x, FS, block_frames=65536)
        b = measure_samples(x, FS, block_frames=777)
        self.assertAlmostEqual(a.integrated_lufs, b.integrated_lufs, places=9)
        self.assertAlmostEqual(a.loudness_range_lu, b.loudness_range_lu, places=9)
        self.assertAlmostEqual(a.true_peak_dbtp, b.true_peak_dbtp, places=9)

    def test_silence_and_short_input(self):
        r = measure_samples(np.zeros((FS * 2, 2)), FS)
        self.assertEqual(r.integrated_lufs, float("-inf"))
        self.assertEqual(r.to_dict()["integrated_lufs"], None)
        r = measure_samples(sine(-20, 0.3)[:, None], FS)
        self.assertEqual(r.integrated_lufs, float("-inf"))  # no complete 400 ms block

    def test_mono_reads_3_lu_below_dual_mono(self):
        mono = measure_samples(sine(-20, 5)[:, None], FS).integrated_lufs
        dual = measure_samples(stereo(sine(-20, 5)), FS).integrated_lufs
        self.assertAlmostEqual(dual - mono, 10 * math.log10(2), places=3)

    def test_rejects_unsupported_layout(self):
        with self.assertRaises(ValueError):
            LoudnessMeter(FS, 6)

    def test_other_rates(self):
        for fs in (44100, 96000, 16000):
            r = measure_samples(stereo(sine(-23, 10, fs=fs)), fs)
            self.assertLessEqual(abs(r.integrated_lufs - -23.0), 0.1, fs)


class FileAndCliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="oar-loudness-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_measure_file_all_bit_depths(self):
        x = stereo(sine(-23, 6))
        for width in (2, 3, 4):
            path = self.tmp / f"tone{width}.wav"
            write_wav(path, x, FS, width)
            r = measure_file(path)
            self.assertLessEqual(abs(r.integrated_lufs - -23.0), 0.1, width)
            self.assertAlmostEqual(r.sample_peak_dbfs, -23.0, delta=0.01)

    def test_cli_json_and_target(self):
        path = self.tmp / "tone.wav"
        write_wav(path, stereo(sine(-23, 6)), FS, 3)
        before = path.read_bytes()
        out = subprocess.run([sys.executable, str(ROOT / "master.py"), "measure", str(path),
                              "--target", "streaming", "--json"], capture_output=True, text=True, check=True)
        data = json.loads(out.stdout)
        self.assertAlmostEqual(data["integrated_lufs"], -23.0, delta=0.1)
        self.assertAlmostEqual(data["gain_to_target_db"], 9.0, delta=0.1)
        self.assertAlmostEqual(data["true_peak_after_gain_dbtp"], -14.0, delta=0.1)
        self.assertEqual(path.read_bytes(), before)  # measuring never touches the source
        text = subprocess.run([sys.executable, str(ROOT / "master.py"), "measure", str(path)],
                              capture_output=True, text=True, check=True).stdout
        self.assertIn("LUFS", text)
        bad = subprocess.run([sys.executable, str(ROOT / "master.py"), "measure", str(self.tmp / "missing.wav")],
                             capture_output=True, text=True)
        self.assertEqual(bad.returncode, 1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_matches_ffmpeg_ebur128(self):
        rng = np.random.default_rng(7)
        for fs, channels in ((48000, 2), (44100, 1)):
            n = fs * 30
            white = rng.standard_normal((n, channels))
            spec = np.fft.rfft(white, axis=0) / np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / fs), 20))[:, None]
            x = np.fft.irfft(spec, n, axis=0)
            env = np.repeat(10 ** (rng.uniform(-20, 0, size=(n // fs * 4 + 1, 1)) / 20), fs // 4, axis=0)[:n]
            x = x / np.abs(x).max() * 0.5 * env
            path = self.tmp / f"noise{fs}.wav"
            write_wav(path, x, fs, 3)
            ours = measure_file(path)
            log = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-af",
                                  "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
            summary = log[log.rfind("Summary"):]

            def field(name):
                return float(re.search(name + r":\s+(-?[\d.]+)", summary).group(1))

            self.assertLessEqual(abs(ours.integrated_lufs - field(" I")), 0.15)
            self.assertLessEqual(abs(ours.loudness_range_lu - field("LRA")), 0.5)
            self.assertLessEqual(abs(ours.true_peak_dbtp - field("Peak")), 0.3)


if __name__ == "__main__":
    unittest.main()
