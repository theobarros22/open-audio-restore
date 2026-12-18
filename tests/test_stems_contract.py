"""Tests for streaming WAV diagnostics (antiphase/clipping) and P5 2-stem contract."""
from __future__ import annotations

from array import array
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave

from oar.backends.stems import (
    STEMS_MODEL_MANIFESTS,
    StemsConfig,
    StemsModelAdapter,
)
from oar.diagnostics import diagnose_wav
from oar.models import ModelManifest
from oar.render import RenderCancelled

ROOT = Path(__file__).resolve().parent.parent
TEST_OUTPUT = ROOT / "test-output" / "p5-tests"


def _write_wav(path: Path, rate_hz: int, channels: int, interleaved: array) -> None:
    if sys.byteorder != "little":
        interleaved = array("h", interleaved)
        interleaved.byteswap()
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, rate_hz, 0, "NONE", ""))
        wav.writeframes(interleaved.tobytes())


def _read_wav_info(path: Path) -> tuple[int, int, int, array]:
    with wave.open(str(path), "rb") as wav:
        ch = wav.getnchannels()
        sr = wav.getframerate()
        nf = wav.getnframes()
        samples = array("h")
        samples.frombytes(wav.readframes(nf))
        if sys.byteorder != "little":
            samples.byteswap()
        return ch, sr, nf, samples


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        TEST_OUTPUT.mkdir(parents=True, exist_ok=True)
        self.workdir = Path(tempfile.mkdtemp(prefix="p5-", dir=TEST_OUTPUT))

    def tearDown(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


class TestAudioDiagnostics(_TempDirTestCase):
    def test_antiphase_clipping_detection_and_recommended_channel(self) -> None:
        rate = 16000
        frames = 4000
        buf = array("h")
        for i in range(frames):
            # L clips heavily; R is inverted (-0.85 * L) and clips far less
            val = round(38000 * math.sin(2.0 * math.pi * 440.0 * i / rate))
            left = max(-32768, min(32767, val))
            right = max(-32768, min(32767, round(-0.85 * val)))
            buf.append(left)
            buf.append(right)
        src = self.workdir / "antiphase_clip.wav"
        _write_wav(src, rate, 2, buf)

        diag = diagnose_wav(src, block_frames=512)
        self.assertTrue(diag.antiphase_detected)
        self.assertLess(diag.lr_correlation, -0.95)
        self.assertGreater(diag.clipped_samples[0], diag.clipped_samples[1])
        self.assertGreater(diag.clip_events[0], 0)
        self.assertEqual(diag.recommended_channel, 1)
        self.assertTrue(len(diag.warnings) >= 2)

        # CLI diagnose --json
        proc = subprocess.run(
            [sys.executable, str(ROOT / "audio.py"), "diagnose", str(src), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["antiphase_detected"])
        self.assertEqual(payload["recommended_channel"], 1)
        self.assertEqual(payload["clipped_samples"], list(diag.clipped_samples))

    def test_clean_mono_and_bounded_reads(self) -> None:
        rate = 16000
        frames = 2500
        buf = array("h", (round(10000 * math.sin(2 * math.pi * 300 * i / rate)) for i in range(frames)))
        src = self.workdir / "clean_mono.wav"
        _write_wav(src, rate, 1, buf)

        orig_readframes = wave.Wave_read.readframes
        observed: list[int] = []

        def spy(self_wav, nframes):
            observed.append(nframes)
            return orig_readframes(self_wav, nframes)

        with mock.patch.object(wave.Wave_read, "readframes", spy):
            diag = diagnose_wav(src, block_frames=512)

        self.assertEqual(diag.lr_correlation, 1.0)
        self.assertFalse(diag.antiphase_detected)
        self.assertEqual(diag.clipped_samples, (0,))
        self.assertIsNone(diag.recommended_channel)
        self.assertTrue(observed)
        self.assertTrue(all(0 < n <= 512 for n in observed))


class TestStemsModelAdapter(_TempDirTestCase):
    def _make_manifest(self, delay_frames: int = 0) -> ModelManifest:
        base = STEMS_MODEL_MANIFESTS["mdx-net-inst-hq3-onnx"]
        return ModelManifest(
            model_id=base.model_id,
            version=base.version,
            task=base.task,
            provenance_url=base.provenance_url,
            code_license=base.code_license,
            weights_license=base.weights_license,
            filename=base.filename,
            sha256=base.sha256,
            size_bytes=base.size_bytes,
            sample_rate_hz=16000,
            input_shape=base.input_shape,
            output_shape=base.output_shape,
            stateful=base.stateful,
            delay_frames=delay_frames,
            providers=base.providers,
        )

    def _make_mix_wav(self, name: str = "mix.wav", frames: int = 4096) -> Path:
        rate = 16000
        buf = array("h")
        for i in range(frames):
            v = 0.5 * math.sin(2 * math.pi * 440 * i / rate)
            a = 0.1 * math.sin(2 * math.pi * 120 * i / rate)
            s = max(-32768, min(32767, round((v + a) * 32768.0)))
            buf.append(s)
            buf.append(s)
        path = self.workdir / name
        _write_wav(path, rate, 2, buf)
        return path

    def test_residual_accompaniment_alignment_and_balanced_mix(self) -> None:
        src = self._make_mix_wav()
        src_sha = _sha256(src)

        def runner(samples: list[float], rate_hz: int, provider: str):
            # Extract 75% as vocal estimate
            return ([x * 0.75 for x in samples], None)

        adapter = StemsModelAdapter(self._make_manifest(delay_frames=0), runner=runner)
        voc_out = self.workdir / "vocal.wav"
        acc_out = self.workdir / "accompaniment.wav"
        mix_out = self.workdir / "balanced_mix.wav"

        res = adapter.process(
            src,
            config=StemsConfig(
                mode="residual_accompaniment",
                vocal_gain_db=-6.0,
                accompaniment_gain_db=10.0,
            ),
            output_paths={"vocal": voc_out, "accompaniment": acc_out, "mix": mix_out},
        )
        self.assertLess(res.sum_consistency_max_err, 1e-5)
        self.assertEqual(res.clipped_mix_samples, 0)
        self.assertGreater(res.vocal_to_accompaniment_db, 8.0)
        self.assertEqual(_sha256(src), src_sha)

        for out_p in (voc_out, acc_out, mix_out):
            ch, sr, nf, samples = _read_wav_info(out_p)
            self.assertEqual((ch, sr, nf), (2, 16000, 4096))
            if out_p == mix_out:
                peak = max(abs(min(samples)), abs(max(samples))) / 32768.0
                self.assertLessEqual(peak, 0.90)

    def test_dual_estimate_sum_consistency_and_delay_compensation(self) -> None:
        frames = 2048
        delay = 128
        buf = array("h", [0] * frames)
        buf[500] = 20000
        src = self.workdir / "impulse_mono.wav"
        _write_wav(src, 16000, 1, buf)

        def delayed_runner(samples: list[float], rate_hz: int, provider: str):
            voc = [0.0] * delay + [x * 0.6 for x in samples]
            acc = [0.0] * delay + [x * 0.3 for x in samples]  # 0.1 intentional discrepancy
            return voc, acc

        adapter = StemsModelAdapter(self._make_manifest(delay_frames=delay), runner=delayed_runner)
        voc_out = self.workdir / "voc_delay.wav"
        acc_out = self.workdir / "acc_delay.wav"
        res = adapter.process(
            src,
            config=StemsConfig(mode="dual_estimate"),
            output_paths={"vocal": voc_out, "accompaniment": acc_out},
        )
        self.assertGreater(res.sum_consistency_max_err, 0.05)
        _, _, nf, voc_samples = _read_wav_info(voc_out)
        self.assertEqual(nf, frames)
        # Impulse must align back to exact frame 500 after delay compensation
        peak_idx = max(range(len(voc_samples)), key=lambda i: abs(voc_samples[i]))
        self.assertEqual(peak_idx, 500)

    def test_nan_guard_cancellation_collision_and_missing_runtime(self) -> None:
        src = self._make_mix_wav(frames=1024)

        # NaN guard writes zero files
        nan_adapter = StemsModelAdapter(
            self._make_manifest(),
            runner=lambda s, r, p: ([float("nan")] * len(s), None),
        )
        voc_nan = self.workdir / "nan_voc.wav"
        with self.assertRaises(ValueError):
            nan_adapter.process(src, output_paths={"vocal": voc_nan})
        self.assertFalse(voc_nan.exists())

        # Cancellation writes zero files
        ok_adapter = StemsModelAdapter(
            self._make_manifest(),
            runner=lambda s, r, p: (list(s), None),
        )
        voc_cancel = self.workdir / "cancel_voc.wav"
        with self.assertRaises(RenderCancelled):
            ok_adapter.process(
                src,
                output_paths={"vocal": voc_cancel},
                is_cancelled=lambda: True,
            )
        self.assertFalse(voc_cancel.exists())

        # Existing destination preserves sentinel and does not create sibling
        sentinel = self.workdir / "existing_acc.wav"
        sentinel.write_bytes(b"KEEP_ME")
        voc_sib = self.workdir / "sib_voc.wav"
        with self.assertRaises(ValueError):
            ok_adapter.process(
                src,
                output_paths={"vocal": voc_sib, "accompaniment": sentinel},
            )
        self.assertEqual(sentinel.read_bytes(), b"KEEP_ME")
        self.assertFalse(voc_sib.exists())

        # Missing runtime/weights with runner=None fails without implicit download
        no_runner = StemsModelAdapter(self._make_manifest(), models_dir=self.workdir / "empty_models")
        with self.assertRaises((RuntimeError, FileNotFoundError)):
            no_runner.process(src)

    def test_incomplete_model_output_is_rejected_instead_of_padded(self) -> None:
        src = self._make_mix_wav(frames=1024)
        output = self.workdir / "incomplete.wav"
        adapter = StemsModelAdapter(self._make_manifest(), runner=lambda s, r, p: (s[:-1], None))
        with self.assertRaisesRegex(ValueError, "length"):
            adapter.process(src, output_paths={"vocal": output})
        self.assertFalse(output.exists())

    def test_wrong_sample_rate_does_not_run_model(self) -> None:
        src = self._make_mix_wav(frames=1024)
        called = []
        adapter = StemsModelAdapter(STEMS_MODEL_MANIFESTS["mdx-net-inst-hq3-onnx"],
                                    runner=lambda s, r, p: (called.append(True) or s, None))
        with self.assertRaisesRegex(ValueError, "sample rate"):
            adapter.process(src)
        self.assertEqual(called, [])

    def test_memory_budget_fails_before_reading_audio(self) -> None:
        src = self._make_mix_wav(frames=1024)
        adapter = StemsModelAdapter(self._make_manifest(), runner=lambda s, r, p: (s, None))
        with mock.patch('oar.backends.stems.read_blocks', side_effect=AssertionError('read occurred')):
            with self.assertRaisesRegex(ValueError, 'memory budget'):
                adapter.process(src, config=StemsConfig(max_working_bytes=1024))


if __name__ == "__main__":
    unittest.main()
