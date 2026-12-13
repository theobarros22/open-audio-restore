"""Local neural voice enhancement adapter with explicit stereo, delay, and fallback contracts."""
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
from oar.models import (
    ModelManifest,
    describe_model,
    onnxruntime_available,
    verify_model_artifact,
)
from oar.profile import NoiseProfile, learn_profile
from oar.render import (
    ProfileDenoiseOp,
    RenderCancelled,
    RenderRequest,
    render,
    write_wav_atomic,
)
from oar.spectral import SourceFingerprint, StftConfig
from oar.timeline import SampleSpan

_PCM16_FULL_SCALE = 32768.0
_VALID_STEREO_MODES = frozenset({"independent", "explicit_downmix_mono"})
_VALID_OUTPUT_NAMES = frozenset({"treated", "residual"})

# Reference opt-in manifests with valid 64-hex placeholder SHA-256 digests.
# Real user-installed weights must match verified release checksums before execution.
VOICE_MODEL_MANIFESTS: dict[str, ModelManifest] = {
    "deepfilternet3-cpu": ModelManifest(
        model_id="deepfilternet3-cpu",
        version="0.5.6-reference-opt-in",
        task="voice_denoise",
        provenance_url="https://github.com/Rikorose/DeepFilterNet",
        code_license="MIT OR Apache-2.0",
        weights_license="MIT OR Apache-2.0",
        filename="deepfilternet3-cpu.onnx",
        sha256="0" * 64,
        size_bytes=8_600_000,
        sample_rate_hz=48000,
        input_shape=(1, "frames"),
        output_shape=(1, "frames"),
        stateful=True,
        delay_frames=480,
        providers=("CPUExecutionProvider",),
    ),
    "dpdfnet2-cpu": ModelManifest(
        model_id="dpdfnet2-cpu",
        version="2.0.0-reference-opt-in",
        task="voice_denoise",
        provenance_url="https://github.com/ceva-ip/DPDFNet",
        code_license="MIT",
        weights_license="MIT",
        filename="dpdfnet2-cpu.onnx",
        sha256="1" * 64,
        size_bytes=6_400_000,
        sample_rate_hz=48000,
        input_shape=(1, "frames"),
        output_shape=(1, "frames"),
        stateful=True,
        delay_frames=480,
        providers=("CPUExecutionProvider",),
    ),
}


def _validate_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return float(value)


@dataclass(frozen=True)
class VoiceEnhanceConfig:
    """Configuration for local neural voice enhancement and fallback behavior."""

    dry_wet: float = 1.0
    attenuation_limit_db: float | None = 12.0
    stereo_mode: str = "independent"
    allow_resample: bool = False
    provider: str = "CPUExecutionProvider"
    allow_cpu_fallback: bool = True
    allow_classic_fallback: bool = True

    def __post_init__(self) -> None:
        dry_wet = _validate_real(self.dry_wet, "dry_wet")
        if not (0.0 <= dry_wet <= 1.0):
            raise ValueError("dry_wet must satisfy 0.0 <= dry_wet <= 1.0.")
        if self.attenuation_limit_db is not None:
            atten = _validate_real(self.attenuation_limit_db, "attenuation_limit_db")
            if not (0.0 < atten <= 60.0):
                raise ValueError("attenuation_limit_db must be None or satisfy 0.0 < db <= 60.0.")
        if not isinstance(self.stereo_mode, str) or self.stereo_mode not in _VALID_STEREO_MODES:
            raise ValueError(
                "stereo_mode must be 'independent' or 'explicit_downmix_mono'."
            )
        if not isinstance(self.allow_resample, bool):
            raise ValueError("allow_resample must be a boolean.")
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("provider must be a non-empty string.")
        if not isinstance(self.allow_cpu_fallback, bool):
            raise ValueError("allow_cpu_fallback must be a boolean.")
        if not isinstance(self.allow_classic_fallback, bool):
            raise ValueError("allow_classic_fallback must be a boolean.")


@dataclass(frozen=True)
class VoiceProcessResult:
    """Outputs, routing metadata, and diagnostics from voice enhancement."""

    source: Path
    span: SampleSpan
    rate_hz: int
    channels: int
    frames: int
    backend: str
    provider_used: str
    fallback_reason: str | None
    stereo_mode: str
    resampled_from_hz: int | None
    output_paths: dict[str, Path]
    output_hashes: dict[str, str]
    treated_float: tuple[array, ...] | None = None
    residual_float: tuple[array, ...] | None = None
    warnings: tuple[str, ...] = ()


def _resample_linear(
    samples: list[float],
    src_rate: int,
    dst_rate: int,
    target_len: int | None = None,
) -> list[float]:
    """Linearly resample a mono float signal between sample rates."""
    src_len = len(samples)
    if src_len == 0:
        return []
    out_len = (
        max(1, int(round(src_len * dst_rate / src_rate)))
        if target_len is None
        else target_len
    )
    if src_rate == dst_rate and out_len == src_len:
        return list(samples)
    if src_len == 1:
        return [samples[0]] * out_len

    ratio = src_rate / dst_rate
    max_idx = src_len - 1
    out = [0.0] * out_len
    for i in range(out_len):
        pos = i * ratio
        if pos <= 0.0:
            out[i] = samples[0]
        elif pos >= max_idx:
            out[i] = samples[max_idx]
        else:
            lo = int(pos)
            frac = pos - lo
            out[i] = samples[lo] * (1.0 - frac) + samples[lo + 1] * frac
    return out


def _quantize_normalized_channels(
    channels: tuple[array, ...],
) -> tuple[tuple[array, ...], int]:
    """Quantize normalized float64 channels in [-1.0, 1.0] to signed 16-bit PCM."""
    clipped = 0
    out: list[array] = []
    for ch_arr in channels:
        pcm = array("h")
        append = pcm.append
        for v in ch_arr:
            q = round(v * _PCM16_FULL_SCALE)
            if q < -32768:
                q = -32768
                clipped += 1
            elif q > 32767:
                q = 32767
                clipped += 1
            append(q)
        out.append(pcm)
    return tuple(out), clipped


def _iter_interleaved_pcm16_chunks(
    pcm_channels: tuple[array, ...],
    block_frames: int,
) -> list[bytes]:
    """Build little-endian interleaved PCM16 byte chunks for atomic WAV export."""
    n_channels = len(pcm_channels)
    n_frames = len(pcm_channels[0])
    needs_swap = sys.byteorder != "little"
    chunks: list[bytes] = []

    if n_channels == 1:
        mono = pcm_channels[0]
        for start in range(0, n_frames, block_frames):
            part = mono[start : start + block_frames]
            if needs_swap:
                part.byteswap()
            chunks.append(part.tobytes())
        return chunks

    left, right = pcm_channels
    for start in range(0, n_frames, block_frames):
        end = min(n_frames, start + block_frames)
        interleaved = array("h", [0]) * ((end - start) * 2)
        interleaved[0::2] = left[start:end]
        interleaved[1::2] = right[start:end]
        if needs_swap:
            interleaved.byteswap()
        chunks.append(interleaved.tobytes())
    return chunks


def _validate_output_paths(output_paths: dict[str, Path] | None) -> dict[str, Path] | None:
    if output_paths is None:
        return None
    if not isinstance(output_paths, dict):
        raise ValueError("output_paths must be a dictionary or None.")
    if not output_paths:
        return {}
    resolved: dict[str, Path] = {}
    seen: set[Path] = set()
    for name, raw_dest in output_paths.items():
        if name not in _VALID_OUTPUT_NAMES:
            raise ValueError(f"Unknown output key: {name!r}.")
        dest = Path(raw_dest)
        canonical = dest.resolve()
        if canonical in seen:
            raise ValueError("Duplicate output paths are not allowed.")
        seen.add(canonical)
        if os.path.lexists(dest):
            raise ValueError(f"Output already exists: {dest}")
        if dest.parent.exists() and not dest.parent.is_dir():
            raise ValueError(f"Output parent path is not a directory: {dest.parent}")
        resolved[name] = dest
    return resolved


def _make_onnx_runner(artifact_path: Path) -> Callable[[list[float], int, str], list[float]]:
    """Create a lazy ONNX Runtime inference callable for a verified local model."""

    def _run(samples: list[float], sample_rate_hz: int, provider: str) -> list[float]:
        del sample_rate_hz
        import onnxruntime as ort  # type: ignore[import-not-found]

        session = ort.InferenceSession(str(artifact_path), providers=[provider])
        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]
        raw_out = session.run([output_meta.name], {input_meta.name: [samples]})[0]
        if hasattr(raw_out, "tolist"):
            raw_out = raw_out.tolist()
        if isinstance(raw_out, list) and raw_out and isinstance(raw_out[0], list):
            return [float(x) for x in raw_out[0]]
        return [float(x) for x in raw_out]

    return _run


def _ensure_finite(samples: list[float]) -> None:
    for sample in samples:
        if isinstance(sample, bool) or not isinstance(sample, (int, float)) or not math.isfinite(sample):
            raise ValueError("Model produced non-finite samples (NaN/Inf).")


class VoiceModelAdapter:
    """Adapter running a local voice enhancement model or falling back to classic DSP."""

    def __init__(
        self,
        manifest: ModelManifest,
        *,
        models_dir: Path | str | None = None,
        runner: Callable[[list[float], int, str], list[float]] | None = None,
    ) -> None:
        if not isinstance(manifest, ModelManifest):
            raise ValueError("manifest must be a ModelManifest.")
        if manifest.task != "voice_denoise":
            raise ValueError(
                f"VoiceModelAdapter requires task='voice_denoise', got {manifest.task!r}."
            )
        self.manifest = manifest
        self.models_dir = Path(models_dir) if models_dir is not None else None
        self._runner = runner

    def describe(self) -> dict[str, Any]:
        """Return readiness metadata for this adapter's model manifest."""
        return describe_model(self.manifest, models_dir=self.models_dir)

    def _resolve_runner(
        self,
    ) -> tuple[Callable[[list[float], int, str], list[float]] | None, Exception | None]:
        if self._runner is not None:
            return self._runner, None
        if not onnxruntime_available():
            return None, RuntimeError("ONNX Runtime is not installed.")
        try:
            artifact = verify_model_artifact(self.manifest, self.models_dir)
        except (FileNotFoundError, ValueError) as exc:
            return None, exc
        return _make_onnx_runner(artifact), None

    def process(
        self,
        source: Path | str,
        span: SampleSpan | None = None,
        config: VoiceEnhanceConfig | None = None,
        *,
        output_paths: dict[str, Path] | None = None,
        fallback_profile: NoiseProfile | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        return_samples: bool = False,
    ) -> VoiceProcessResult:
        """Process a WAV span with the configured voice model or classic DSP fallback."""

        def _check_cancelled() -> None:
            if is_cancelled is not None and is_cancelled():
                raise RenderCancelled("Voice processing cancelled.")

        def _emit(stage: str, progress: float) -> None:
            if on_event is not None:
                on_event({"stage": stage, "progress": max(0.0, min(1.0, progress))})

        _check_cancelled()

        cfg = VoiceEnhanceConfig() if config is None else config
        if not isinstance(cfg, VoiceEnhanceConfig):
            raise ValueError("config must be a VoiceEnhanceConfig.")

        source_path = Path(source)
        info = probe(source_path)
        if info.sample_width != 2:
            # Refuse instead of silently writing a 16-bit result from a deeper source.
            raise ValueError("Voice enhancement currently supports 16-bit PCM sources only.")
        fp_before = SourceFingerprint.from_path(source_path)
        if span is not None and not isinstance(span, SampleSpan):
            raise ValueError("span must be a SampleSpan or None.")
        target_span = SampleSpan(0, info.frames) if span is None else span
        target_span.validate_for(info.frames)
        if target_span.frames <= 0:
            raise ValueError("Voice processing span must be non-empty.")

        resolved_outputs = _validate_output_paths(output_paths)
        runner, unavailable_err = self._resolve_runner()

        if runner is None:
            if not cfg.allow_classic_fallback:
                assert unavailable_err is not None
                raise unavailable_err

            fallback_reason = str(unavailable_err) if unavailable_err is not None else "Model unavailable."
            warnings_list = ["Classic fallback active: model/runtime unavailable."]
            stft_cfg = StftConfig()
            operations: tuple[ProfileDenoiseOp, ...] = ()
            profiles: dict[str, NoiseProfile] | None = None
            if fallback_profile is not None:
                try:
                    fallback_profile.validate_compatible(info, stft_cfg)
                except ValueError as exc:
                    warnings_list.append(
                        f"Fallback noise profile incompatible ({exc}); returning unmodified audio."
                    )
                else:
                    limit_db = min(
                        30.0,
                        12.0 if cfg.attenuation_limit_db is None else cfg.attenuation_limit_db,
                    )
                    operations = (
                        ProfileDenoiseOp(
                            profile_id=fallback_profile.profile_id,
                            limit_db=limit_db,
                        ),
                    )
                    profiles = {fallback_profile.profile_id: fallback_profile}

            req_outputs = (
                tuple(resolved_outputs.keys())
                if resolved_outputs
                else ("treated", "residual")
            )
            classic_result = render(
                RenderRequest(
                    source=source_path,
                    span=target_span,
                    operations=operations,
                    outputs=req_outputs,
                    output_paths=resolved_outputs if resolved_outputs else None,
                    profiles=profiles,
                    config=stft_cfg,
                    expected_fingerprint=fp_before,
                ),
                on_event=on_event,
                is_cancelled=is_cancelled,
                return_samples=return_samples,
            )
            warnings_list.extend(classic_result.warnings)

            treated_norm: tuple[array, ...] | None = None
            residual_norm: tuple[array, ...] | None = None
            if return_samples:
                if classic_result.treated_float is not None:
                    treated_norm = tuple(
                        array("d", (v / _PCM16_FULL_SCALE for v in ch))
                        for ch in classic_result.treated_float
                    )
                if classic_result.residual_float is not None:
                    residual_norm = tuple(
                        array("d", (v / _PCM16_FULL_SCALE for v in ch))
                        for ch in classic_result.residual_float
                    )

            return VoiceProcessResult(
                source=source_path,
                span=target_span,
                rate_hz=info.rate_hz,
                channels=info.channels,
                frames=target_span.frames,
                backend="classic_fallback",
                provider_used="classic_dsp",
                fallback_reason=fallback_reason,
                stereo_mode=cfg.stereo_mode,
                resampled_from_hz=None,
                output_paths=classic_result.output_paths,
                output_hashes=classic_result.output_hashes,
                treated_float=treated_norm,
                residual_float=residual_norm,
                warnings=tuple(warnings_list),
            )

        # Model path is available; enforce sample-rate contract before reading audio.
        warnings_list: list[str] = []
        resampled_from_hz: int | None = None
        model_rate = self.manifest.sample_rate_hz
        if info.rate_hz != model_rate:
            if not cfg.allow_resample:
                raise ValueError(
                    f"Model requires {model_rate} Hz; input is {info.rate_hz} Hz "
                    "(set allow_resample=True to resample)."
                )
            resampled_from_hz = info.rate_hz
            warnings_list.append(
                f"Resampled input from {info.rate_hz} Hz to {model_rate} Hz for model inference."
            )

        _emit("voice_model", 0.0)

        raw_channels: list[list[float]] = [[] for _ in range(info.channels)]
        needs_swap = sys.byteorder != "little"
        for block in read_blocks(
            source_path,
            span=target_span,
            block_frames=DEFAULT_BLOCK_FRAMES,
        ):
            _check_cancelled()
            pcm = array("h")
            pcm.frombytes(block.pcm16)
            if needs_swap:
                pcm.byteswap()
            if info.channels == 1:
                raw_channels[0].extend(s / _PCM16_FULL_SCALE for s in pcm)
            else:
                raw_channels[0].extend(s / _PCM16_FULL_SCALE for s in pcm[0::2])
                raw_channels[1].extend(s / _PCM16_FULL_SCALE for s in pcm[1::2])

        if info.channels == 2 and cfg.stereo_mode == "explicit_downmix_mono":
            dry_channels = [
                [0.5 * (l + r) for l, r in zip(raw_channels[0], raw_channels[1])]
            ]
            out_channels = 1
            warnings_list.append(
                "Stereo input explicitly downmixed to mono (stereo_mode='explicit_downmix_mono')."
            )
        else:
            dry_channels = raw_channels
            out_channels = info.channels

        provider_used = cfg.provider
        delay = self.manifest.delay_frames
        dry_wet = cfg.dry_wet
        dry_scale = 1.0 - dry_wet
        treated_channels: list[array] = []
        residual_channels: list[array] = []

        for ch_idx, dry in enumerate(dry_channels):
            _check_cancelled()
            if resampled_from_hz is not None:
                model_in = _resample_linear(dry, info.rate_hz, model_rate)
            else:
                model_in = list(dry)

            model_in_len = len(model_in)
            padded_in = model_in + ([0.0] * delay) if delay > 0 else model_in

            try:
                raw_wet = runner(padded_in, model_rate, provider_used)
            except RuntimeError as exc:
                if provider_used != "CPUExecutionProvider" and cfg.allow_cpu_fallback:
                    warnings_list.append(
                        f"Provider {provider_used!r} failed ({exc}); fell back to 'CPUExecutionProvider'."
                    )
                    provider_used = "CPUExecutionProvider"
                    raw_wet = runner(padded_in, model_rate, provider_used)
                else:
                    raise

            _check_cancelled()
            raw_wet_list = [float(x) if not isinstance(x, bool) else x for x in raw_wet]
            _ensure_finite(raw_wet_list)

            # Compensate declared model delay and preserve exact frame count.
            aligned = raw_wet_list[delay : delay + model_in_len]
            if len(aligned) < model_in_len:
                aligned.extend([0.0] * (model_in_len - len(aligned)))

            if resampled_from_hz is not None:
                wet = _resample_linear(aligned, model_rate, info.rate_hz, target_len=target_span.frames)
                _ensure_finite(wet)
            else:
                wet = aligned

            treated_arr = array("d", (dry_wet * w + dry_scale * d for d, w in zip(dry, wet)))
            residual_arr = array("d", (d - t for d, t in zip(dry, treated_arr)))
            treated_channels.append(treated_arr)
            residual_channels.append(residual_arr)
            _emit("voice_model", 0.9 * (ch_idx + 1) / out_channels)

        _check_cancelled()
        if SourceFingerprint.from_path(source_path) != fp_before:
            raise ValueError("Source WAV changed during voice processing.")

        treated_tuple = tuple(treated_channels)
        residual_tuple = tuple(residual_channels)

        output_paths_out: dict[str, Path] = {}
        output_hashes: dict[str, str] = {}

        def check_publication() -> None:
            _check_cancelled()
            if SourceFingerprint.from_path(source_path) != fp_before:
                raise ValueError("Source WAV changed during voice processing.")

        def checked_chunks(chunks):
            for chunk in chunks:
                _check_cancelled()
                yield chunk

        if resolved_outputs:
            clipped_total = 0
            written_paths: list[Path] = []
            try:
                for out_name, dest_path in resolved_outputs.items():
                    _check_cancelled()
                    ch_data = treated_tuple if out_name == "treated" else residual_tuple
                    pcm_channels, clipped = _quantize_normalized_channels(ch_data)
                    clipped_total += clipped
                    chunks = _iter_interleaved_pcm16_chunks(pcm_channels, DEFAULT_BLOCK_FRAMES)
                    sha_hex = write_wav_atomic(
                        dest_path, info.rate_hz, out_channels, checked_chunks(chunks),
                        before_publish=check_publication,
                    )
                    written_paths.append(dest_path)
                    output_paths_out[out_name] = dest_path
                    output_hashes[out_name] = sha_hex
                _emit("voice_model", 1.0)
                check_publication()
            except BaseException:
                for path in written_paths:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise
            if clipped_total > 0:
                warnings_list.append(
                    f"Clipped {clipped_total} sample(s) during 16-bit PCM quantization."
                )
        else:
            _emit("voice_model", 1.0)
            check_publication()

        return VoiceProcessResult(
            source=source_path,
            span=target_span,
            rate_hz=info.rate_hz,
            channels=out_channels,
            frames=target_span.frames,
            backend="model",
            provider_used=provider_used,
            fallback_reason=None,
            stereo_mode=cfg.stereo_mode,
            resampled_from_hz=resampled_from_hz,
            output_paths=output_paths_out,
            output_hashes=output_hashes,
            treated_float=treated_tuple if return_samples else None,
            residual_float=residual_tuple if return_samples else None,
            warnings=tuple(warnings_list),
        )
