"""P5 2-stem vocal/accompaniment separation adapter and balanced mix contract."""
from __future__ import annotations

from array import array
from collections.abc import Callable
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Any

from oar.audio_io import DEFAULT_BLOCK_FRAMES, probe, read_blocks
from oar.models import ModelManifest, onnxruntime_available, verify_model_artifact
from oar.render import RenderCancelled, write_wav_atomic
from oar.spectral import SourceFingerprint
from oar.timeline import SampleSpan

# Development-only metadata: hashes and several model properties are placeholders.
# Do not treat these manifests as verified artifacts or licensing declarations.
STEMS_MODEL_MANIFESTS: dict[str, ModelManifest] = {
    "mdx-net-inst-hq3-onnx": ModelManifest(
        model_id="mdx-net-inst-hq3-onnx",
        version="1.0.0",
        task="stems",
        provenance_url="https://github.com/kuielab/mdx-net-submission",
        code_license="MIT",
        weights_license="Unverified; verify distribution and weights license",
        filename="UVR-MDX-NET-Inst_HQ_3.onnx",
        sha256="3" * 64,
        size_bytes=66_800_000,
        sample_rate_hz=44100,
        input_shape=("batch", 4, 3072, 256),
        output_shape=("batch", 4, 3072, 256),
        stateful=False,
        delay_frames=0,
        providers=("CPUExecutionProvider",),
    ),
    "bs-roformer-ep317-vocal": ModelManifest(
        model_id="bs-roformer-ep317-vocal",
        version="1.0.0",
        task="stems",
        provenance_url="https://github.com/nomadkaraoke/python-audio-separator",
        code_license="MIT",
        weights_license="Unverified; verify distribution and weights license",
        filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        sha256="4" * 64,
        size_bytes=639_000_000,
        sample_rate_hz=44100,
        input_shape=("batch", 2, "frames"),
        output_shape=("batch", 2, "frames"),
        stateful=False,
        delay_frames=480,
        providers=("CPUExecutionProvider",),
    ),
}

_VALID_MODES = frozenset({"residual_accompaniment", "dual_estimate"})
_VALID_OUTPUT_KEYS = frozenset({"vocal", "accompaniment", "mix"})
_MIX_CEILING = 0.89  # ~ -1.01 dBFS


@dataclass(frozen=True)
class StemsConfig:
    """Configuration for 2-stem vocal/accompaniment separation and remixing."""

    mode: str = "residual_accompaniment"
    vocal_gain_db: float = 0.0
    accompaniment_gain_db: float = 0.0
    provider: str = "CPUExecutionProvider"
    allow_cpu_fallback: bool = True
    allow_resample: bool = False
    max_working_bytes: int = 512 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}.")
        for name, val in (
            ("vocal_gain_db", self.vocal_gain_db),
            ("accompaniment_gain_db", self.accompaniment_gain_db),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not -48.0 <= val <= 24.0
            ):
                raise ValueError(f"{name} must be finite and within [-48.0, 24.0] dB.")
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("provider must be a non-empty string.")
        if not isinstance(self.allow_cpu_fallback, bool):
            raise ValueError("allow_cpu_fallback must be a boolean.")
        if not isinstance(self.allow_resample, bool):
            raise ValueError("allow_resample must be a boolean.")
        if isinstance(self.max_working_bytes, bool) or not isinstance(self.max_working_bytes, int) or self.max_working_bytes <= 0:
            raise ValueError("max_working_bytes must be a positive integer.")


@dataclass(frozen=True)
class StemsResult:
    """Outcome, balance metrics, and output metadata from 2-stem separation."""

    source: Path
    span: SampleSpan
    rate_hz: int
    channels: int
    frames: int
    mode: str
    provider_used: str
    vocal_rms_dbfs: float
    accompaniment_rms_dbfs: float
    vocal_to_accompaniment_db: float
    sum_consistency_max_err: float
    output_paths: dict[str, Path]
    output_hashes: dict[str, str]
    clipped_mix_samples: int
    warnings: tuple[str, ...] = ()


def _rms_dbfs(channels_data: list[list[float]]) -> float:
    total_sq = 0.0
    total_n = 0
    for ch in channels_data:
        total_sq += sum(x * x for x in ch)
        total_n += len(ch)
    if total_n == 0:
        return -180.0
    return 20.0 * math.log10(max(1e-9, math.sqrt(total_sq / total_n)))


def _compensate_delay(samples: list[float], delay_frames: int, target_len: int) -> list[float]:
    if len(samples) != delay_frames + target_len:
        raise ValueError("Model output length must equal input length plus declared delay.")
    if delay_frames > 0:
        shifted = samples[delay_frames:]
    else:
        shifted = list(samples)
    return shifted[:target_len]


def _check_finite(samples: list[float], label: str) -> None:
    for value in samples:
        if not math.isfinite(value):
            raise ValueError(f"Model produced non-finite samples (NaN/Inf) in {label}.")


def _interleave_pcm16_bytes(channels_data: list[list[float]]) -> bytes:
    n_channels = len(channels_data)
    n_frames = len(channels_data[0]) if n_channels else 0
    out = array("h")
    if n_channels == 1:
        ch0 = channels_data[0]
        out.extend(max(-32768, min(32767, round(v * 32768.0))) for v in ch0)
    else:
        ch0, ch1 = channels_data[0], channels_data[1]
        for i in range(n_frames):
            out.append(max(-32768, min(32767, round(ch0[i] * 32768.0))))
            out.append(max(-32768, min(32767, round(ch1[i] * 32768.0))))
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def _soft_limit(value: float, ceiling: float = _MIX_CEILING) -> float:
    if value > ceiling:
        return ceiling
    if value < -ceiling:
        return -ceiling
    return value


class StemsModelAdapter:
    """Offline-safe 2-stem vocal/accompaniment separation adapter."""

    def __init__(
        self,
        manifest: ModelManifest,
        *,
        models_dir: Path | str | None = None,
        runner: Callable[[list[float], int, str], tuple[list[float], list[float] | None]] | None = None,
        stereo_runner: Callable[[list[list[float]], int, str], tuple[list[list[float]], list[list[float]] | None]] | None = None,
    ) -> None:
        if manifest.task != "stems":
            raise ValueError("StemsModelAdapter requires a manifest with task='stems'.")
        self.manifest = manifest
        self.models_dir = Path(models_dir) if models_dir is not None else None
        if runner is not None and stereo_runner is not None:
            raise ValueError("Provide only one stems runner.")
        self._runner = runner
        self._stereo_runner = stereo_runner

    def process(
        self,
        source: Path | str,
        span: SampleSpan | None = None,
        config: StemsConfig | None = None,
        *,
        output_paths: dict[str, Path] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> StemsResult:
        cfg = StemsConfig() if config is None else config
        info = probe(source)
        if info.rate_hz != self.manifest.sample_rate_hz and not (
            cfg.allow_resample and self._stereo_runner is not None
        ):
            raise ValueError("Source sample rate does not match the stems model sample rate.")
        fp_before = SourceFingerprint.from_path(info.path)
        target_span = SampleSpan(0, info.frames) if span is None else span
        target_span.validate_for(info.frames)
        if target_span.frames <= 0:
            raise ValueError("Render span must contain at least one frame.")
        # Estimate Python floats/lists and buffers, not the model's own memory or a hard RSS cap.
        estimated_frames = target_span.frames
        if cfg.allow_resample and self._stereo_runner is not None:
            model_frames = (
                target_span.frames * self.manifest.sample_rate_hz + info.rate_hz - 1
            ) // info.rate_hz
            estimated_frames = max(estimated_frames, model_frames)
        estimated_bytes = 1024 * 1024 + estimated_frames * info.channels * 512
        if estimated_bytes > cfg.max_working_bytes:
            raise ValueError("Estimated stems memory exceeds memory budget; select a shorter interval.")

        resolved_outputs: dict[str, Path] = {}
        if output_paths:
            seen: set[Path] = set()
            for key, raw_path in output_paths.items():
                if key not in _VALID_OUTPUT_KEYS:
                    raise ValueError(f"Unsupported output key '{key}'.")
                dest = Path(raw_path)
                resolved = dest.resolve()
                if resolved in seen:
                    raise ValueError("Duplicate output path in output_paths.")
                seen.add(resolved)
                if os.path.lexists(dest):
                    raise ValueError("Output already exists.")
                resolved_outputs[key] = dest

        if self._runner is None and self._stereo_runner is None:
            if not onnxruntime_available():
                raise RuntimeError(
                    "ONNX Runtime is not installed and no stems runner was provided."
                )
            verify_model_artifact(self.manifest, self.models_dir)
            raise RuntimeError(
                "Direct ONNX stems execution requires a model-specific runner adapter."
            )

        if is_cancelled is not None and is_cancelled():
            raise RenderCancelled("Stems separation cancelled.")

        # Read bounded span into planar normalized float channels
        planar: list[list[float]] = [[] for _ in range(info.channels)]
        for block in read_blocks(info.path, span=target_span, block_frames=DEFAULT_BLOCK_FRAMES):
            if is_cancelled is not None and is_cancelled():
                raise RenderCancelled("Stems separation cancelled.")
            samples = array("h")
            samples.frombytes(block.pcm16)
            if sys.byteorder != "little":
                samples.byteswap()
            for c in range(info.channels):
                planar[c].extend(v / 32768.0 for v in samples[c::info.channels])

        provider_used = cfg.provider
        warnings: list[str] = []
        vocals: list[list[float]] = []
        accompaniments: list[list[float]] = []

        joint_vocals = None
        joint_accompaniments = None
        if self._stereo_runner is not None:
            if is_cancelled is not None and is_cancelled():
                raise RenderCancelled("Stems separation cancelled.")
            if on_event is not None:
                on_event({"stage": "stems", "progress": 0.0})
            try:
                joint_vocals, joint_accompaniments = self._stereo_runner(planar, info.rate_hz, provider_used)
            except RuntimeError as exc:
                if provider_used != "CPUExecutionProvider" and cfg.allow_cpu_fallback:
                    warnings.append(
                        f"Provider '{provider_used}' failed ({exc}); fell back to CPUExecutionProvider."
                    )
                    provider_used = "CPUExecutionProvider"
                    joint_vocals, joint_accompaniments = self._stereo_runner(planar, info.rate_hz, provider_used)
                else:
                    raise
            if len(joint_vocals) != info.channels:
                raise ValueError("Joint vocal output must contain one channel per input channel.")
            if joint_accompaniments is not None and len(joint_accompaniments) != info.channels:
                raise ValueError("Joint accompaniment output must contain one channel per input channel.")

        for c in range(info.channels):
            if is_cancelled is not None and is_cancelled():
                raise RenderCancelled("Stems separation cancelled.")
            if on_event is not None and self._stereo_runner is None:
                on_event({"stage": "stems", "progress": c / info.channels, "channel": c})

            dry = planar[c]
            if joint_vocals is not None:
                voc_raw = joint_vocals[c]
                acc_raw = joint_accompaniments[c] if joint_accompaniments is not None else None
            else:
                try:
                    voc_raw, acc_raw = self._runner(dry, info.rate_hz, provider_used)
                except RuntimeError as exc:
                    if provider_used != "CPUExecutionProvider" and cfg.allow_cpu_fallback:
                        warnings.append(
                            f"Provider '{provider_used}' failed ({exc}); fell back to CPUExecutionProvider."
                        )
                        provider_used = "CPUExecutionProvider"
                        voc_raw, acc_raw = self._runner(dry, info.rate_hz, provider_used)
                    else:
                        raise

            _check_finite(voc_raw, "vocal")
            voc = _compensate_delay(voc_raw, self.manifest.delay_frames, len(dry))

            if cfg.mode == "residual_accompaniment":
                acc = [d - v for d, v in zip(dry, voc)]
            else:
                if acc_raw is None:
                    raise ValueError("dual_estimate mode requires runner to return an accompaniment estimate.")
                _check_finite(acc_raw, "accompaniment")
                acc = _compensate_delay(acc_raw, self.manifest.delay_frames, len(dry))

            vocals.append(voc)
            accompaniments.append(acc)

        if is_cancelled is not None and is_cancelled():
            raise RenderCancelled("Stems separation cancelled.")
        if SourceFingerprint.from_path(info.path) != fp_before:
            raise ValueError("Source WAV changed during stems separation.")

        sum_err = 0.0
        for c in range(info.channels):
            for d, v, a in zip(planar[c], vocals[c], accompaniments[c]):
                err = abs((v + a) - d)
                if err > sum_err:
                    sum_err = err

        vocal_rms = _rms_dbfs(vocals)
        acc_rms = _rms_dbfs(accompaniments)
        gap_db = vocal_rms - acc_rms

        clipped_mix = 0
        mix_channels: list[list[float]] | None = None
        if "mix" in resolved_outputs:
            v_gain = 10.0 ** (cfg.vocal_gain_db / 20.0)
            a_gain = 10.0 ** (cfg.accompaniment_gain_db / 20.0)
            mix_channels = []
            for c in range(info.channels):
                ch_mix: list[float] = []
                for v, a in zip(vocals[c], accompaniments[c]):
                    raw_m = v * v_gain + a * a_gain
                    lim = _soft_limit(raw_m, _MIX_CEILING)
                    if abs(lim * 32768.0) >= 32600:
                        clipped_mix += 1
                    ch_mix.append(lim)
                mix_channels.append(ch_mix)

        written_paths: dict[str, Path] = {}
        written_hashes: dict[str, str] = {}
        published_order: list[Path] = []
        payload_map: dict[str, list[list[float]]] = {
            "vocal": vocals,
            "accompaniment": accompaniments,
        }
        if mix_channels is not None:
            payload_map["mix"] = mix_channels

        def check_publication() -> None:
            if is_cancelled is not None and is_cancelled():
                raise RenderCancelled("Stems separation cancelled.")
            if SourceFingerprint.from_path(info.path) != fp_before:
                raise ValueError("Source WAV changed during stems separation.")

        def checked_chunks(data: bytes):
            chunk_bytes = DEFAULT_BLOCK_FRAMES * info.channels * 2
            for start in range(0, len(data), chunk_bytes):
                check_publication()
                yield data[start:start + chunk_bytes]

        try:
            for key, dest in resolved_outputs.items():
                check_publication()
                pcm_bytes = _interleave_pcm16_bytes(payload_map[key])
                check_publication()
                digest = write_wav_atomic(dest, info.rate_hz, info.channels,
                                          checked_chunks(pcm_bytes), before_publish=check_publication)
                published_order.append(dest)
                written_paths[key] = dest
                written_hashes[key] = digest
            if on_event is not None:
                on_event({"stage": "stems", "progress": 1.0})
            check_publication()
        except BaseException:
            for path in published_order:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

        return StemsResult(
            source=info.path,
            span=target_span,
            rate_hz=info.rate_hz,
            channels=info.channels,
            frames=target_span.frames,
            mode=cfg.mode,
            provider_used=provider_used,
            vocal_rms_dbfs=round(vocal_rms, 2),
            accompaniment_rms_dbfs=round(acc_rms, 2),
            vocal_to_accompaniment_db=round(gap_db, 2),
            sum_consistency_max_err=sum_err,
            output_paths=written_paths,
            output_hashes=written_hashes,
            clipped_mix_samples=clipped_mix,
            warnings=tuple(warnings),
        )
