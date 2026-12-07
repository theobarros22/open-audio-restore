"""Contract and regression tests for P3 jobs, model manifests, voice adapter, and benchmarks."""

from __future__ import annotations

from array import array
import hashlib
import math
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock
import wave

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TEST_OUTPUT_ROOT = REPO_ROOT / "test-output" / "p3-tests"

from benchmarks.run import run_baseline_benchmark  # noqa: E402
from oar.audio_io import probe  # noqa: E402
from oar.backends.voice import (  # noqa: E402
    VoiceEnhanceConfig,
    VoiceModelAdapter,
)
from oar.jobs import JobController, JobState, JobStatus  # noqa: E402
from oar.models import (  # noqa: E402
    ModelManifest,
    describe_model,
    verify_model_artifact,
)
from oar.render import RenderCancelled  # noqa: E402


_PCM16_FULL_SCALE = 32768.0


def _clamp_pcm16(value: float) -> int:
    rounded = round(value)
    if rounded > 32767:
        return 32767
    if rounded < -32768:
        return -32768
    return rounded


def _to_le_pcm16(samples: array) -> bytes:
    out = array("h", samples)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def _from_le_pcm16(data: bytes) -> array:
    samples = array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def _write_wav_channels(path: Path, rate_hz: int, channels_data: list[array]) -> Path:
    """Write a mono or stereo 16-bit PCM WAV from per-channel signed int16 arrays."""
    channels = len(channels_data)
    if channels not in (1, 2):
        raise ValueError("Expected 1 or 2 channels.")
    frames = len(channels_data[0])
    if any(len(ch) != frames for ch in channels_data):
        raise ValueError("Channel lengths must match.")

    if channels == 1:
        interleaved = array("h", channels_data[0])
    else:
        interleaved = array("h", [0]) * (frames * 2)
        interleaved[0::2] = channels_data[0]
        interleaved[1::2] = channels_data[1]

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate_hz)
        wav.writeframes(_to_le_pcm16(interleaved))
    return path


def _read_wav_channels(path: Path) -> tuple[int, int, int, list[array]]:
    """Read a 16-bit PCM WAV and return (rate_hz, channels, frames, [ch0, ...])."""
    with wave.open(str(path), "rb") as wav:
        rate_hz = wav.getframerate()
        channels = wav.getnchannels()
        frames = wav.getnframes()
        raw = wav.readframes(frames)
    interleaved = _from_le_pcm16(raw)
    if channels == 1:
        return rate_hz, 1, frames, [interleaved]
    return rate_hz, channels, frames, [interleaved[0::2], interleaved[1::2]]


def _sine_channel(frames: int, rate_hz: int, freq_hz: float, amplitude: float = 16000.0) -> array:
    step = math.tau * freq_hz / rate_hz
    return array("h", (_clamp_pcm16(amplitude * math.sin(step * i)) for i in range(frames)))


def _goertzel_magnitude(samples: array, rate_hz: int, target_hz: float) -> float:
    """Deterministic single-frequency DFT magnitude for verifying channel tone separation."""
    n = len(samples)
    if n == 0:
        return 0.0
    k = round(n * target_hz / rate_hz)
    omega = math.tau * k / n
    coeff = 2.0 * math.cos(omega)
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for sample in samples:
        s0 = (float(sample) / _PCM16_FULL_SCALE) + coeff * s1 - s2
        s2 = s1
        s1 = s0
    power = s1 * s1 + s2 * s2 - coeff * s1 * s2
    return math.sqrt(max(power, 0.0)) / n


def _make_manifest(**overrides: object) -> ModelManifest:
    payload = b"open-audio-restore-dummy-onnx-weights-v1"
    defaults: dict[str, object] = {
        "model_id": "dpdfnet2-voice",
        "version": "1.0.0",
        "task": "voice_denoise",
        "provenance_url": "https://example.invalid/models/dpdfnet2-voice-1.0.0.onnx",
        "code_license": "MIT",
        "weights_license": "Apache-2.0",
        "filename": "dpdfnet2-voice.onnx",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
        "sample_rate_hz": 48000,
        "input_shape": (1, "frames"),
        "output_shape": (1, "frames"),
        "stateful": False,
        "delay_frames": 0,
        "providers": ("CPUExecutionProvider",),
    }
    defaults.update(overrides)
    return ModelManifest(**defaults)  # type: ignore[arg-type]


class _TempDirTestCase(unittest.TestCase):
    """Base test case storing temporary artifacts under test-output/p3-tests/."""

    def setUp(self) -> None:
        TEST_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.tmp_dir = Path(tempfile.mkdtemp(prefix=f"{self._testMethodName}-", dir=TEST_OUTPUT_ROOT))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        try:
            if TEST_OUTPUT_ROOT.exists() and not any(TEST_OUTPUT_ROOT.iterdir()):
                TEST_OUTPUT_ROOT.rmdir()
        except OSError:
            pass


class TestJobController(unittest.TestCase):
    """Lifecycle, cancellation, error recovery, and concurrency tests for JobController."""

    def test_lifecycle_queued_running_succeeded_with_progress_and_result(self) -> None:
        controller = JobController()
        events: list[JobStatus] = []

        def worker(emit_progress, is_cancelled):
            self.assertFalse(is_cancelled())
            emit_progress({"stage": "prepare", "progress": 0.25, "message": "Preparing"})
            emit_progress({"stage": "process", "progress": 0.75, "message": "Processing"})
            return {"frames": 2048, "ok": True}

        job_id = controller.submit(worker, on_event=events.append)
        final = controller.wait(timeout=5.0)

        self.assertIsNotNone(final)
        assert final is not None
        self.assertEqual(final.job_id, job_id)
        self.assertEqual(final.state, JobState.SUCCEEDED)
        self.assertAlmostEqual(final.progress, 1.0)
        self.assertEqual(final.result, {"frames": 2048, "ok": True})
        self.assertIsNone(final.error)
        self.assertEqual(controller.status, final)

        states = [event.state for event in events]
        self.assertEqual(states[0], JobState.QUEUED)
        self.assertIn(JobState.RUNNING, states)
        self.assertEqual(states[-1], JobState.SUCCEEDED)

        running_progress = [e.progress for e in events if e.state == JobState.RUNNING]
        self.assertIn(0.25, running_progress)
        self.assertIn(0.75, running_progress)

    def test_cooperative_cancellation_sets_cancelled_and_clears_result(self) -> None:
        controller = JobController()
        started = threading.Event()
        waiter = threading.Event()

        def worker(emit_progress, is_cancelled):
            emit_progress({"stage": "running", "progress": 0.1})
            started.set()
            for _ in range(500):
                if is_cancelled():
                    raise RenderCancelled("Cancelled by test")
                waiter.wait(0.01)
            return "should-not-complete"

        job_id = controller.submit(worker)
        self.assertTrue(started.wait(timeout=5.0), "Worker did not start in time.")
        self.assertTrue(controller.cancel(job_id))

        final = controller.wait(timeout=5.0)
        self.assertIsNotNone(final)
        assert final is not None
        self.assertEqual(final.state, JobState.CANCELLED)
        self.assertIsNone(final.result)

    def test_failure_populates_error_and_recoverable_flags(self) -> None:
        for exc_cls, message, expected_recoverable in (
            (ValueError, "invalid sample rate", True),
            (OSError, "disk full", True),
            (RuntimeError, "unexpected internal bug", False),
        ):
            with self.subTest(exc=exc_cls.__name__):
                controller = JobController()

                def worker(_emit_progress, _is_cancelled, _exc_cls=exc_cls, _msg=message):
                    raise _exc_cls(_msg)

                controller.submit(worker)
                final = controller.wait(timeout=5.0)
                self.assertIsNotNone(final)
                assert final is not None
                self.assertEqual(final.state, JobState.FAILED)
                self.assertEqual(final.error, message)
                self.assertIs(final.recoverable, expected_recoverable)
                self.assertIsNone(final.result)

    def test_single_worker_guard_rejects_concurrent_submission(self) -> None:
        controller = JobController()
        started = threading.Event()
        release = threading.Event()

        def blocking_worker(_emit_progress, _is_cancelled):
            started.set()
            release.wait(timeout=5.0)
            return "done"

        controller.submit(blocking_worker)
        try:
            self.assertTrue(started.wait(timeout=5.0), "First worker did not start.")
            with self.assertRaises(RuntimeError):
                controller.submit(lambda _emit, _cancelled: "second")
        finally:
            release.set()

        final = controller.wait(timeout=5.0)
        self.assertIsNotNone(final)
        assert final is not None
        self.assertEqual(final.state, JobState.SUCCEEDED)
        self.assertEqual(final.result, "done")


class TestModelManifestAndVerification(_TempDirTestCase):
    """Schema validation, offline artifact integrity checks, and model readiness reporting."""

    def test_manifest_round_trip_to_dict_and_from_dict(self) -> None:
        manifest = _make_manifest(
            delay_frames=480,
            stateful=True,
            providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        )
        serialized = manifest.to_dict()
        restored = ModelManifest.from_dict(serialized)
        self.assertEqual(restored, manifest)
        self.assertEqual(restored.to_dict(), serialized)

    def test_manifest_rejects_path_traversal_bad_hash_and_invalid_numeric_fields(self) -> None:
        invalid_cases: list[tuple[str, dict[str, object]]] = [
            ("path_traversal_parent", {"filename": "../evil.onnx"}),
            ("path_traversal_subdir_posix", {"filename": "sub/evil.onnx"}),
            ("path_traversal_subdir_win", {"filename": r"sub\evil.onnx"}),
            ("bad_sha256_short", {"sha256": "deadbeef"}),
            ("bad_sha256_uppercase", {"sha256": "A" * 64}),
            ("bad_sha256_non_hex", {"sha256": "g" * 64}),
            ("zero_size_bytes", {"size_bytes": 0}),
            ("negative_size_bytes", {"size_bytes": -128}),
            ("zero_sample_rate", {"sample_rate_hz": 0}),
            ("negative_sample_rate", {"sample_rate_hz": -16000}),
            ("negative_delay_frames", {"delay_frames": -1}),
        ]
        for label, overrides in invalid_cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    _make_manifest(**overrides)

    def test_verify_model_artifact_missing_wrong_size_tampered_and_valid(self) -> None:
        payload = b"verified-onnx-model-bytes-1234567890"
        manifest = _make_manifest(
            filename="voice_model.onnx",
            sha256=hashlib.sha256(payload).hexdigest(),
            size_bytes=len(payload),
        )

        # Missing file raises FileNotFoundError with zero network access.
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("No network calls allowed")):
            with self.assertRaises(FileNotFoundError):
                verify_model_artifact(manifest, models_dir=self.tmp_dir)

        artifact_path = self.tmp_dir / manifest.filename

        # Wrong file size raises ValueError.
        artifact_path.write_bytes(payload[:-1])
        with self.assertRaises(ValueError):
            verify_model_artifact(manifest, models_dir=self.tmp_dir)

        # Same size but tampered bytes raises ValueError.
        tampered = b"X" + payload[1:]
        self.assertEqual(len(tampered), len(payload))
        artifact_path.write_bytes(tampered)
        with self.assertRaises(ValueError):
            verify_model_artifact(manifest, models_dir=self.tmp_dir)

        # Valid matching file returns resolved Path.
        artifact_path.write_bytes(payload)
        resolved = verify_model_artifact(manifest, models_dir=self.tmp_dir)
        self.assertEqual(resolved, artifact_path.resolve())

    def test_describe_model_reports_missing_weights_missing_runtime_and_ready(self) -> None:
        payload = b"model-weights-for-describe-test"
        manifest = _make_manifest(
            filename="describe_test.onnx",
            sha256=hashlib.sha256(payload).hexdigest(),
            size_bytes=len(payload),
        )

        missing = describe_model(manifest, models_dir=self.tmp_dir)
        self.assertEqual(missing["status"], "missing_weights")
        self.assertFalse(missing["artifact_verified"])
        self.assertTrue(missing["classic_fallback_available"])

        (self.tmp_dir / manifest.filename).write_bytes(payload)

        with mock.patch("oar.models.onnxruntime_available", return_value=False):
            no_runtime = describe_model(manifest, models_dir=self.tmp_dir)
        self.assertEqual(no_runtime["status"], "missing_runtime")
        self.assertTrue(no_runtime["artifact_verified"])
        self.assertFalse(no_runtime["runtime_available"])
        self.assertTrue(no_runtime["classic_fallback_available"])

        with mock.patch("oar.models.onnxruntime_available", return_value=True):
            ready = describe_model(manifest, models_dir=self.tmp_dir)
        self.assertEqual(ready["status"], "ready")
        self.assertTrue(ready["artifact_verified"])
        self.assertTrue(ready["runtime_available"])
        self.assertTrue(ready["classic_fallback_available"])


class TestVoiceModelAdapterRegressions(_TempDirTestCase):
    """Regression suite for VoiceModelAdapter numerical, alignment, routing, and fallback guarantees."""

    def test_nan_and_inf_guard_raises_and_writes_zero_output_files(self) -> None:
        src = _write_wav_channels(
            self.tmp_dir / "input.wav",
            16000,
            [_sine_channel(1600, 16000, 440.0)],
        )
        manifest = _make_manifest(sample_rate_hz=16000, delay_frames=0)

        for label, bad_value in (("nan", float("nan")), ("inf", float("inf"))):
            with self.subTest(bad_value=label):
                out_dir = self.tmp_dir / f"out-{label}"
                out_dir.mkdir(parents=True, exist_ok=True)
                treated_path = out_dir / "treated.wav"
                residual_path = out_dir / "residual.wav"

                def bad_runner(samples: list[float], _rate_hz: int, _provider: str, _v: float = bad_value) -> list[float]:
                    out = list(samples)
                    out[len(out) // 2] = _v
                    return out

                adapter = VoiceModelAdapter(manifest, runner=bad_runner, models_dir=self.tmp_dir)
                with self.assertRaises(ValueError):
                    adapter.process(
                        src,
                        output_paths={"treated": treated_path, "residual": residual_path},
                    )

                self.assertEqual(list(out_dir.iterdir()), [], "No output or temp files may remain after NaN/Inf error.")

    def test_long_silence_preserves_exact_frames_and_finite_zeros(self) -> None:
        rate_hz = 16000
        frames = 2 * rate_hz  # 2 seconds of pure silence
        src = _write_wav_channels(
            self.tmp_dir / "silence.wav",
            rate_hz,
            [array("h", [0]) * frames],
        )
        manifest = _make_manifest(sample_rate_hz=rate_hz, delay_frames=0)

        def identity_runner(samples: list[float], _rate_hz: int, _provider: str) -> list[float]:
            return list(samples)

        treated_path = self.tmp_dir / "silence_treated.wav"
        adapter = VoiceModelAdapter(manifest, runner=identity_runner, models_dir=self.tmp_dir)
        result = adapter.process(
            src,
            output_paths={"treated": treated_path},
            return_samples=True,
        )

        self.assertEqual(result.frames, frames)
        self.assertIsNotNone(result.treated_float)
        assert result.treated_float is not None
        self.assertEqual(len(result.treated_float[0]), frames)
        self.assertTrue(all(math.isfinite(s) and s == 0.0 for s in result.treated_float[0]))
        out_rate, out_ch, out_frames, channels = _read_wav_channels(treated_path)
        self.assertEqual((out_rate, out_ch, out_frames), (rate_hz, 1, frames))
        self.assertTrue(all(s == 0 for s in channels[0]))

    def test_delay_compensation_aligns_impulse_to_original_frame(self) -> None:
        rate_hz = 16000
        frames = 4096
        impulse_frame = 2000
        delay_frames = 480

        mono = array("h", [0]) * frames
        mono[impulse_frame] = 24000
        src = _write_wav_channels(self.tmp_dir / "impulse.wav", rate_hz, [mono])
        manifest = _make_manifest(sample_rate_hz=rate_hz, delay_frames=delay_frames)

        def delayed_runner(samples: list[float], _rate_hz: int, _provider: str) -> list[float]:
            if delay_frames >= len(samples):
                return [0.0] * len(samples)
            return ([0.0] * delay_frames) + list(samples[:-delay_frames])

        treated_path = self.tmp_dir / "impulse_aligned.wav"
        adapter = VoiceModelAdapter(manifest, runner=delayed_runner, models_dir=self.tmp_dir)
        result = adapter.process(
            src,
            output_paths={"treated": treated_path},
        )

        self.assertEqual(result.frames, frames)
        _, _, out_frames, channels = _read_wav_channels(treated_path)
        self.assertEqual(out_frames, frames)
        out_samples = channels[0]
        peak_index = max(range(len(out_samples)), key=lambda idx: abs(out_samples[idx]))
        self.assertEqual(peak_index, impulse_frame)
        self.assertAlmostEqual(out_samples[impulse_frame], 24000, delta=2)

    def test_dry_wet_mix_and_residual_identity_within_tolerance(self) -> None:
        rate_hz = 16000
        frames = 2048
        mono = _sine_channel(frames, rate_hz, 440.0, amplitude=20000.0)
        src = _write_wav_channels(self.tmp_dir / "tone.wav", rate_hz, [mono])
        manifest = _make_manifest(sample_rate_hz=rate_hz, delay_frames=0)

        def half_runner(samples: list[float], _rate_hz: int, _provider: str) -> list[float]:
            return [s * 0.5 for s in samples]

        adapter = VoiceModelAdapter(manifest, runner=half_runner, models_dir=self.tmp_dir)

        # dry_wet=0.0 -> exact dry identity, residual == 0.
        res_dry = adapter.process(
            src,
            config=VoiceEnhanceConfig(dry_wet=0.0),
            return_samples=True,
        )
        orig_float = [float(s) / _PCM16_FULL_SCALE for s in mono]
        assert res_dry.treated_float is not None
        assert res_dry.residual_float is not None
        dry_treated = res_dry.treated_float[0]
        dry_residual = res_dry.residual_float[0]
        self.assertEqual(len(dry_treated), frames)
        for o, t, r in zip(orig_float, dry_treated, dry_residual):
            self.assertAlmostEqual(t, o, delta=1e-6)
            self.assertAlmostEqual(r, 0.0, delta=1e-6)

        # dry_wet=0.5 with 0.5 attenuation -> 0.75 amplitude, treated + residual == original within 1e-5.
        res_mid = adapter.process(
            src,
            config=VoiceEnhanceConfig(dry_wet=0.5),
            return_samples=True,
        )
        assert res_mid.treated_float is not None
        assert res_mid.residual_float is not None
        mid_treated = res_mid.treated_float[0]
        mid_residual = res_mid.residual_float[0]
        for o, t, r in zip(orig_float, mid_treated, mid_residual):
            self.assertAlmostEqual(t, 0.75 * o, delta=1e-5)
            self.assertAlmostEqual(t + r, o, delta=1e-5)

    def test_stereo_independent_vs_explicit_downmix_mono(self) -> None:
        rate_hz = 16000
        frames = 2048
        left = _sine_channel(frames, rate_hz, 440.0, amplitude=16000.0)
        right = _sine_channel(frames, rate_hz, 880.0, amplitude=16000.0)
        src = _write_wav_channels(self.tmp_dir / "stereo.wav", rate_hz, [left, right])
        manifest = _make_manifest(sample_rate_hz=rate_hz, delay_frames=0)

        def identity_runner(samples: list[float], _rate_hz: int, _provider: str) -> list[float]:
            return list(samples)

        adapter = VoiceModelAdapter(manifest, runner=identity_runner, models_dir=self.tmp_dir)

        indep_path = self.tmp_dir / "stereo_independent.wav"
        res_indep = adapter.process(
            src,
            config=VoiceEnhanceConfig(stereo_mode="independent"),
            output_paths={"treated": indep_path},
        )
        self.assertEqual(res_indep.stereo_mode, "independent")
        self.assertEqual(res_indep.channels, 2)
        _, out_ch, out_frames, indep_channels = _read_wav_channels(indep_path)
        self.assertEqual(out_ch, 2)
        self.assertEqual(out_frames, frames)
        # Left stays 440 Hz dominant; right stays 880 Hz dominant.
        self.assertGreater(
            _goertzel_magnitude(indep_channels[0], rate_hz, 440.0),
            10.0 * _goertzel_magnitude(indep_channels[0], rate_hz, 880.0),
        )
        self.assertGreater(
            _goertzel_magnitude(indep_channels[1], rate_hz, 880.0),
            10.0 * _goertzel_magnitude(indep_channels[1], rate_hz, 440.0),
        )

        mono_path = self.tmp_dir / "stereo_downmix.wav"
        res_mono = adapter.process(
            src,
            config=VoiceEnhanceConfig(stereo_mode="explicit_downmix_mono"),
            output_paths={"treated": mono_path},
        )
        self.assertEqual(res_mono.stereo_mode, "explicit_downmix_mono")
        self.assertEqual(res_mono.channels, 1)
        info = probe(mono_path)
        self.assertEqual(info.channels, 1)
        self.assertEqual(info.frames, frames)

    def test_sample_rate_mismatch_rejects_or_resamples_round_trip(self) -> None:
        src_rate = 16000
        frames = 2400
        src = _write_wav_channels(
            self.tmp_dir / "speech_16k.wav",
            src_rate,
            [_sine_channel(frames, src_rate, 300.0, amplitude=14000.0)],
        )
        manifest = _make_manifest(sample_rate_hz=48000, delay_frames=0)
        seen_rates: list[int] = []

        def recording_runner(samples: list[float], rate_hz: int, _provider: str) -> list[float]:
            seen_rates.append(rate_hz)
            return list(samples)

        adapter = VoiceModelAdapter(manifest, runner=recording_runner, models_dir=self.tmp_dir)

        with self.assertRaises(ValueError):
            adapter.process(
                src,
                config=VoiceEnhanceConfig(allow_resample=False),
            )

        out_path = self.tmp_dir / "resampled_16k.wav"
        result = adapter.process(
            src,
            config=VoiceEnhanceConfig(allow_resample=True),
            output_paths={"treated": out_path},
        )
        self.assertIn(48000, seen_rates)
        self.assertEqual(result.rate_hz, src_rate)
        self.assertEqual(result.frames, frames)
        info = probe(out_path)
        self.assertEqual(info.rate_hz, src_rate)
        self.assertEqual(info.frames, frames)

    def test_gpu_to_cpu_provider_fallback_emits_warning(self) -> None:
        src = _write_wav_channels(
            self.tmp_dir / "gpu_fallback.wav",
            16000,
            [_sine_channel(1600, 16000, 440.0)],
        )
        manifest = _make_manifest(
            sample_rate_hz=16000,
            delay_frames=0,
            providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        )
        providers_tried: list[str] = []

        def flaky_gpu_runner(samples: list[float], _rate_hz: int, provider: str) -> list[float]:
            providers_tried.append(provider)
            if provider == "CUDAExecutionProvider":
                raise RuntimeError("CUDA OOM")
            return list(samples)

        out_path = self.tmp_dir / "gpu_fallback_out.wav"
        adapter = VoiceModelAdapter(manifest, runner=flaky_gpu_runner, models_dir=self.tmp_dir)
        result = adapter.process(
            src,
            config=VoiceEnhanceConfig(
                provider="CUDAExecutionProvider",
                allow_cpu_fallback=True,
            ),
            output_paths={"treated": out_path},
        )

        self.assertEqual(providers_tried, ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(result.provider_used, "CPUExecutionProvider")
        self.assertTrue(result.warnings, "Expected a non-empty warning when falling back from GPU to CPU.")
        self.assertTrue(out_path.is_file())

    def test_offline_classic_fallback_when_weights_missing(self) -> None:
        rate_hz = 16000
        frames = 9600
        src = _write_wav_channels(
            self.tmp_dir / "offline_input.wav",
            rate_hz,
            [_sine_channel(frames, rate_hz, 440.0, amplitude=10000.0)],
        )
        manifest = _make_manifest(
            filename="not_installed.onnx",
            sample_rate_hz=rate_hz,
            delay_frames=0,
        )

        adapter = VoiceModelAdapter(manifest, runner=None, models_dir=self.tmp_dir)

        with self.assertRaises((FileNotFoundError, RuntimeError)):
            adapter.process(
                src,
                config=VoiceEnhanceConfig(allow_classic_fallback=False),
            )

        out_path = self.tmp_dir / "offline_classic.wav"
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("Fallback must stay offline")):
            result = adapter.process(
                src,
                config=VoiceEnhanceConfig(allow_classic_fallback=True),
                output_paths={"treated": out_path},
            )

        self.assertEqual(result.backend, "classic_fallback")
        self.assertTrue(out_path.is_file())
        info = probe(out_path)
        self.assertEqual(info.frames, frames)
        self.assertEqual(info.rate_hz, rate_hz)

    def test_cooperative_cancellation_leaves_zero_output_or_temp_files(self) -> None:
        src = _write_wav_channels(
            self.tmp_dir / "cancel_input.wav",
            16000,
            [_sine_channel(2048, 16000, 440.0)],
        )
        manifest = _make_manifest(sample_rate_hz=16000, delay_frames=0)
        out_dir = self.tmp_dir / "cancel_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        treated_path = out_dir / "treated.wav"
        residual_path = out_dir / "residual.wav"

        def identity_runner(samples: list[float], _rate_hz: int, _provider: str) -> list[float]:
            return list(samples)

        adapter = VoiceModelAdapter(manifest, runner=identity_runner, models_dir=self.tmp_dir)
        with self.assertRaises(RenderCancelled):
            adapter.process(
                src,
                output_paths={"treated": treated_path, "residual": residual_path},
                is_cancelled=lambda: True,
            )

        self.assertEqual(list(out_dir.iterdir()), [], "Cancelled run must leave zero output or temp files.")


class TestBenchmarkHarnessRepeatability(_TempDirTestCase):
    """Determinism and repeatability verification for benchmarks.run.run_baseline_benchmark."""

    def test_baseline_benchmark_identical_across_two_runs_with_same_seed(self) -> None:
        run_a_dir = self.tmp_dir / "run_a"
        run_b_dir = self.tmp_dir / "run_b"

        report_a = run_baseline_benchmark(run_a_dir, seed=12345)
        report_b = run_baseline_benchmark(run_b_dir, seed=12345)

        for key in (
            "input_sha256",
            "output_sha256",
            "frames",
            "rate_hz",
            "noise_reduction_db",
            "si_sdr_db",
        ):
            with self.subTest(metric=key):
                self.assertEqual(report_a[key], report_b[key])


if __name__ == "__main__":
    unittest.main()
