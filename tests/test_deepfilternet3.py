"""DeepFilterNet3 port: DSP invariants, bundle safety, resampling and real-model runs.

Real-model tests need onnxruntime and the pinned model in a search directory
(``OAR_MODELS_DIR`` or ``~/.open-audio-restore/models``; fetch it with
``python packaging/fetch_models.py``). They are skipped when it is missing,
unless ``OAR_REQUIRE_MODEL_TESTS=1`` (set in CI), which turns the skip into a failure.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oar import resample  # noqa: E402
from oar.audio_io import probe  # noqa: E402
from oar.backends import deepfilternet as dfn  # noqa: E402
from oar.backends.voice import (  # noqa: E402
    VOICE_MODEL_MANIFESTS,
    VoiceEnhanceConfig,
    VoiceModelAdapter,
)
from oar.models import locate_model_artifact, onnxruntime_available  # noqa: E402

SR = dfn.SAMPLE_RATE_HZ
MANIFEST = VOICE_MODEL_MANIFESTS["deepfilternet3-cpu"]


def _model_path() -> Path | None:
    if not onnxruntime_available():
        return None
    try:
        return locate_model_artifact(MANIFEST)
    except (FileNotFoundError, ValueError):
        return None


def _require_model(test: unittest.TestCase) -> Path:
    path = _model_path()
    if path is None:
        if os.environ.get("OAR_REQUIRE_MODEL_TESTS") == "1":
            test.fail("DeepFilterNet3 model or onnxruntime missing but OAR_REQUIRE_MODEL_TESTS=1.")
        test.skipTest("DeepFilterNet3 model or onnxruntime not installed.")
    return path


def _vowel(seconds: float, rate: int = SR, f0: float = 140.0) -> np.ndarray:
    """Deterministic synthetic voiced sound: harmonics shaped by three formants."""
    n = int(seconds * rate)
    t = np.arange(n) / rate
    phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.05 * np.sin(2 * np.pi * 3 * t))) / rate
    x = np.zeros(n)
    for k in range(1, 40):
        if k * f0 >= rate / 2:
            break
        weight = float(np.exp(-((k * f0 - np.array([700.0, 1200.0, 2600.0])) ** 2) / (2 * 200.0**2)).sum())
        x += (weight + 0.05) / k * np.sin(k * phase)
    env = 0.5 * (1 - np.cos(np.pi * np.minimum(t / 0.4, 1))) * (0.7 * np.sin(2 * np.pi * 2.5 * t) ** 2 + 0.3)
    return x / np.abs(x).max() * env * 0.3


def _noisy_vowel(rate: int = SR) -> tuple[np.ndarray, np.ndarray]:
    clean = np.concatenate([np.zeros(rate), _vowel(3.0, rate), np.zeros(rate)])
    noise = np.random.default_rng(7).standard_normal(len(clean)) * 0.02
    return clean, noise


def _db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x)) + 1e-30))


def _write_wav(path: Path, data: np.ndarray, rate: int, width: int) -> None:
    data = np.atleast_2d(data.T).T  # (frames, channels)
    bits = 8 * width
    ints = np.clip(np.rint(data * (1 << (bits - 1))), -(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    ints = ints.astype("<i4").reshape(-1)
    if width == 2:
        raw = ints.astype("<i2").tobytes()
    elif width == 3:
        raw = np.ascontiguousarray(ints.view(np.uint8).reshape(-1, 4)[:, :3]).tobytes()
    else:
        raw = ints.tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setparams((data.shape[1], width, rate, 0, "NONE", ""))
        handle.writeframes(raw)


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        width, ch = handle.getsampwidth(), handle.getnchannels()
        raw = handle.readframes(handle.getnframes())
    if width == 2:
        ints = np.frombuffer(raw, "<i2").astype(np.int64)
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int64)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
    else:
        ints = np.frombuffer(raw, "<i4").astype(np.int64)
    return (ints / float(1 << (8 * width - 1))).reshape(-1, ch)


class DspInvariantTests(unittest.TestCase):
    def test_erb_filterbank_covers_spectrum(self):
        widths = dfn.erb_widths()
        self.assertEqual(len(widths), dfn.NB_ERB)
        self.assertEqual(int(widths.sum()), dfn.FREQ_BINS)
        self.assertGreaterEqual(int(widths.min()), dfn.MIN_NB_ERB_FREQS)
        self.assertTrue(np.all(np.diff(widths[:-1]) >= 0))

    def test_stft_round_trip_is_transparent(self):
        x = np.random.default_rng(1).standard_normal(SR // 2 + 123).astype(np.float32) * 0.1
        frames = (len(x) + dfn.FFT_SIZE) // dfn.HOP_SIZE
        y = dfn._Synthesis().process(dfn.stft_frames(x, 0, frames))
        delay = dfn.FFT_SIZE - dfn.HOP_SIZE
        np.testing.assert_allclose(y[delay : delay + len(x)], x, atol=1e-6)

    def test_feature_state_snapshot_matches_one_pass(self):
        x = np.random.default_rng(2).standard_normal(SR).astype(np.float32) * 0.1
        spec = dfn.stft_frames(x, 0, 90)
        full_erb, full_spec, _ = dfn.compute_features(spec, dfn._NormState.initial())
        state = dfn._NormState.initial()
        a_erb, a_spec, snap = dfn.compute_features(spec[:50], state, snapshot_at=40)
        b_erb, b_spec, _ = dfn.compute_features(spec[40:], snap)
        np.testing.assert_array_equal(a_erb, full_erb[:50])
        np.testing.assert_array_equal(b_erb, full_erb[40:])
        np.testing.assert_array_equal(b_spec, full_spec[40:])

    def test_deep_filter_with_unit_tap_is_identity(self):
        rng = np.random.default_rng(3)
        spec = (rng.standard_normal((20, dfn.FREQ_BINS)) + 1j * rng.standard_normal((20, dfn.FREQ_BINS))).astype(np.complex64)
        coefs = np.zeros((20, dfn.NB_DF, dfn.DF_ORDER), dtype=np.complex64)
        coefs[:, :, dfn.DF_ORDER - 1 - dfn.DF_LOOKAHEAD] = 1.0
        np.testing.assert_allclose(dfn.deep_filter(spec, coefs), spec[:, : dfn.NB_DF], atol=1e-6)
        # A tap one step later reads one frame ahead (lookahead).
        coefs[:] = 0
        coefs[:, :, dfn.DF_ORDER - dfn.DF_LOOKAHEAD] = 1.0
        np.testing.assert_allclose(dfn.deep_filter(spec, coefs)[:-1], spec[1:, : dfn.NB_DF], atol=1e-6)

    def test_invalid_window_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            list(dfn.enhance_iter(None, np.zeros(10), lookahead_frames=1))
        with self.assertRaises(ValueError):
            list(dfn.enhance_iter(None, np.zeros(10), core_frames=10, crossfade_frames=11))


class BundleSafetyTests(unittest.TestCase):
    def _tar(self, members: dict[str, bytes], extra: tarfile.TarInfo | None = None) -> Path:
        tmp = Path(tempfile.mkdtemp())
        path = tmp / "bundle.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            for name, data in members.items():
                info = tarfile.TarInfo(f"tmp/export/{name}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            if extra is not None:
                tar.addfile(extra)
        return path

    def test_reads_expected_members_only_in_memory(self):
        members = {name: name.encode() for name in ("enc.onnx", "erb_dec.onnx", "df_dec.onnx", "config.ini")}
        members["../../evil.txt"] = b"ignored"
        path = self._tar(members)
        found = dfn.read_bundle(path)
        self.assertEqual(sorted(found), sorted(("enc.onnx", "erb_dec.onnx", "df_dec.onnx", "config.ini")))
        self.assertFalse((path.parent / "evil.txt").exists())

    def test_missing_member_or_symlink_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            dfn.read_bundle(self._tar({"enc.onnx": b"x"}))
        link = tarfile.TarInfo("tmp/export/df_dec.onnx")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        members = {name: b"x" for name in ("enc.onnx", "erb_dec.onnx", "config.ini")}
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            dfn.read_bundle(self._tar(members, link))

    def test_manifest_pins_the_official_release(self):
        self.assertEqual(MANIFEST.sha256, "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616")
        self.assertEqual(MANIFEST.size_bytes, 7_983_136)
        self.assertIn("978576aa8400552a4ce9730838c635aa30db5e61", MANIFEST.provenance_url)
        self.assertEqual(MANIFEST.weights_license, "MIT OR Apache-2.0")


class ResampleTests(unittest.TestCase):
    def test_sine_accuracy_and_random_access(self):
        for src, dst in ((44100, 48000), (48000, 44100), (16000, 48000), (96000, 48000)):
            with self.subTest(src=src, dst=dst):
                x = np.sin(2 * np.pi * 1000.0 * np.arange(src) / src)
                n_out = resample.output_length(len(x), src, dst)
                read = resample.zero_padded_reader(x)
                y = resample.resample_range(read, src, dst, 0, n_out)
                ref = np.sin(2 * np.pi * 1000.0 * np.arange(n_out) / dst)
                mid = slice(n_out // 4, 3 * n_out // 4)
                self.assertLess(np.abs(y[mid] - ref[mid]).max(), 1e-4)
                parts = [resample.resample_range(read, src, dst, a, min(n_out, a + 1001)) for a in range(0, n_out, 1001)]
                np.testing.assert_array_equal(np.concatenate(parts), y)

    def test_downsampling_rejects_aliases(self):
        x = np.sin(2 * np.pi * 20000.0 * np.arange(2 * 48000) / 48000)
        y = resample.resample_range(resample.zero_padded_reader(x), 48000, 16000, 0, 32000)
        self.assertLess(np.abs(y[8000:24000]).max(), 1e-4)


class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = _model_path()
        cls.model = dfn.DeepFilterNet3Model(cls.model_path) if cls.model_path else None

    def setUp(self):
        _require_model(self)
        self.tmp = Path(tempfile.mkdtemp(prefix="oar-dfn3-test-"))

    def test_removes_noise_and_keeps_voice(self):
        clean, noise = _noisy_vowel()
        out = dfn.enhance(self.model, clean + noise)
        self.assertEqual(len(out), len(clean))
        self.assertTrue(np.all(np.isfinite(out)))
        quiet = slice(0, SR // 2)
        self.assertLess(_db(out[quiet]), _db(noise[quiet]) - 25.0)
        voiced = slice(int(1.5 * SR), 3 * SR)
        self.assertGreater(np.corrcoef(clean[voiced], out[voiced])[0, 1], 0.98)

    def test_attenuation_limit_keeps_a_noise_floor(self):
        clean, noise = _noisy_vowel()
        out = dfn.enhance(self.model, clean + noise, atten_lim_db=12.0)
        quiet = slice(0, SR // 2)
        reduction = _db(noise[quiet]) - _db(out[quiet])
        self.assertGreater(reduction, 10.0)
        self.assertLess(reduction, 13.0)

    def test_windowed_processing_matches_single_pass(self):
        clean, noise = _noisy_vowel()
        x = np.tile(clean + noise, 2)
        full = dfn.enhance(self.model, x, core_frames=10**6)
        windowed = dfn.enhance(self.model, x, core_frames=300, crossfade_frames=50)
        self.assertEqual(len(windowed), len(full))
        # Only the recurrent warm-up differs (the GRU state is not exported by the
        # ONNX graphs); the deviation stays far below the signal and quality is equal.
        self.assertLess(_db(windowed - full) - _db(full), -20.0)
        reference = np.tile(clean, 2)
        voiced = slice(int(6.5 * SR), 8 * SR)
        corr_full = np.corrcoef(reference[voiced], full[voiced])[0, 1]
        corr_win = np.corrcoef(reference[voiced], windowed[voiced])[0, 1]
        self.assertLess(abs(corr_full - corr_win), 0.005)

    def test_adapter_24_bit_stereo_44k_is_non_destructive(self):
        clean, noise = _noisy_vowel(44100)
        stereo = np.stack([clean + noise, 0.5 * clean + noise], axis=1)
        src = self.tmp / "in24.wav"
        _write_wav(src, stereo, 44100, 3)
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        adapter = VoiceModelAdapter(MANIFEST, models_dir=self.model_path.parent)
        result = adapter.process(
            src,
            config=VoiceEnhanceConfig(attenuation_limit_db=None, allow_resample=True, allow_classic_fallback=False),
            output_paths={"treated": self.tmp / "t.wav", "residual": self.tmp / "r.wav"},
        )
        self.assertEqual(result.backend, "model")
        self.assertEqual(result.resampled_from_hz, 44100)
        self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), digest)
        for name in ("t.wav", "r.wav"):
            info = probe(self.tmp / name)
            self.assertEqual((info.rate_hz, info.channels, info.sample_width, info.frames), (44100, 2, 3, len(clean)))
        dry, treated, residual = (_read_wav(p) for p in (src, self.tmp / "t.wav", self.tmp / "r.wav"))
        np.testing.assert_allclose(treated + residual, dry, atol=2.5 / (1 << 23))
        quiet = slice(0, 44100 // 2)
        self.assertLess(_db(treated[quiet, 0]), _db(dry[quiet, 0]) - 20.0)

    def test_adapter_32_bit_and_cancellation_leave_no_partial_output(self):
        clean, noise = _noisy_vowel()
        src = self.tmp / "in32.wav"
        _write_wav(src, clean + noise, SR, 4)
        adapter = VoiceModelAdapter(MANIFEST, models_dir=self.model_path.parent)
        cfg = VoiceEnhanceConfig(allow_classic_fallback=False)
        result = adapter.process(src, config=cfg, output_paths={"treated": self.tmp / "t32.wav"})
        self.assertEqual(probe(self.tmp / "t32.wav").sample_width, 4)
        self.assertEqual(result.channels, 1)
        calls = {"n": 0}

        def cancel_later() -> bool:
            calls["n"] += 1
            return calls["n"] > 3

        from oar.render import RenderCancelled

        with self.assertRaises(RenderCancelled):
            adapter.process(src, config=cfg, output_paths={"treated": self.tmp / "cancel.wav"},
                            is_cancelled=cancel_later)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["in32.wav", "t32.wav"])

    def test_adapter_refuses_other_rates_without_permission(self):
        src = self.tmp / "in16k.wav"
        _write_wav(src, np.zeros(16000), 16000, 2)
        adapter = VoiceModelAdapter(MANIFEST, models_dir=self.model_path.parent)
        with self.assertRaisesRegex(ValueError, "48000"):
            adapter.process(src, config=VoiceEnhanceConfig(allow_classic_fallback=False))

    def test_cli_voice_command(self):
        clean, noise = _noisy_vowel()
        src = self.tmp / "cli.wav"
        _write_wav(src, clean + noise, SR, 2)
        out = self.tmp / "cli-out.wav"
        run = subprocess.run(
            [sys.executable, str(ROOT / "audio.py"), "voice", str(src), str(out),
             "--limit-db", "0", "--models-dir", str(self.model_path.parent)],
            capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(probe(out).frames, len(clean))
        again = subprocess.run(
            [sys.executable, str(ROOT / "audio.py"), "voice", str(src), str(out),
             "--models-dir", str(self.model_path.parent)],
            capture_output=True, text=True, timeout=300,
        )
        self.assertNotEqual(again.returncode, 0)


class OfflineBehaviourTests(unittest.TestCase):
    def test_cli_without_model_fails_clearly(self):
        tmp = Path(tempfile.mkdtemp(prefix="oar-dfn3-cli-"))
        src = tmp / "in.wav"
        _write_wav(src, np.zeros(4800), SR, 2)
        run = subprocess.run(
            [sys.executable, str(ROOT / "audio.py"), "voice", str(src), str(tmp / "o.wav"),
             "--models-dir", str(tmp / "empty")],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(run.returncode, 1)
        self.assertTrue("not installed" in run.stderr or "ONNX Runtime" in run.stderr, run.stderr)
        self.assertFalse((tmp / "o.wav").exists())


if __name__ == "__main__":
    unittest.main()
