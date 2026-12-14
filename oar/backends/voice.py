"""Local neural voice enhancement adapter with explicit stereo, delay, and fallback contracts."""
from __future__ import annotations

from array import array
from collections.abc import Callable
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any
import wave

import numpy as np

from oar.audio_io import DEFAULT_BLOCK_FRAMES, probe, read_blocks
from oar.dsp import pcm_block, quantize_pcm
from oar.models import (
    ModelManifest,
    describe_model,
    locate_model_artifact,
    onnxruntime_available,
)
from oar import resample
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

# DeepFilterNet3 is the official v0.5.6 ONNX release tarball, pinned by commit
# and SHA-256 (enc/erb_dec/df_dec graphs + config.ini, read in memory, never
# extracted). DPDFNet2 is still a placeholder: its SHA-256 matches no real file,
# so it always reports missing weights and falls back to classic DSP.
DEEPFILTERNET3_URL = (
    "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/"
    "978576aa8400552a4ce9730838c635aa30db5e61/models/DeepFilterNet3_onnx.tar.gz"
)
VOICE_MODEL_MANIFESTS: dict[str, ModelManifest] = {
    "deepfilternet3-cpu": ModelManifest(
        model_id="deepfilternet3-cpu",
        version="0.5.6",
        task="voice_denoise",
        provenance_url=DEEPFILTERNET3_URL,
        code_license="MIT OR Apache-2.0",
        weights_license="MIT OR Apache-2.0",
        filename="DeepFilterNet3_onnx.tar.gz",
        sha256="c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616",
        size_bytes=7_983_136,
        sample_rate_hz=48000,
        input_shape=(1, "frames"),
        output_shape=(1, "frames"),
        stateful=True,
        delay_frames=0,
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
        self._native_models: dict[str, Any] = {}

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
            artifact = locate_model_artifact(self.manifest, self.models_dir)
        except (FileNotFoundError, ValueError) as exc:
            return None, exc
        return _make_onnx_runner(artifact), None

    def _resolve_native(self, cfg: VoiceEnhanceConfig) -> tuple[Any | None, Exception | None]:
        """Load (once) the native engine for this manifest, or explain why not."""
        if not onnxruntime_available():
            return None, RuntimeError("ONNX Runtime is not installed.")
        try:
            artifact = locate_model_artifact(self.manifest, self.models_dir)
        except (FileNotFoundError, ValueError) as exc:
            return None, exc
        loader = _NATIVE_ENGINES[self.manifest.model_id]
        provider = cfg.provider
        key = f"{artifact}|{provider}"
        if key in self._native_models:
            return self._native_models[key], None
        try:
            model = loader(artifact, provider)
        except Exception as exc:  # onnxruntime raises its own exception types
            if provider == "CPUExecutionProvider" or not cfg.allow_cpu_fallback:
                return None, RuntimeError(f"Could not load {self.manifest.model_id}: {exc}")
            try:
                model = loader(artifact, "CPUExecutionProvider")
            except Exception as cpu_exc:
                return None, RuntimeError(f"Could not load {self.manifest.model_id}: {cpu_exc}")
            model.fallback_note = (
                f"Provider {provider!r} failed ({exc}); fell back to 'CPUExecutionProvider'."
            )
        self._native_models[key] = model
        return model, None

    def _process_native(
        self,
        model: Any,
        source_path: Path,
        info: Any,
        span: SampleSpan,
        cfg: VoiceEnhanceConfig,
        resolved_outputs: dict[str, Path] | None,
        fp_before: SourceFingerprint,
        emit: Callable[[str, float], None],
        check_cancelled: Callable[[], None],
        return_samples: bool,
    ) -> VoiceProcessResult:
        """Stream a WAV span through the native model at its native bit depth.

        Memory stays bounded by spooling the 48 kHz model output per channel to
        a temporary float32 file; the original is only ever read.
        """
        from oar.backends import deepfilternet as dfn

        warnings_list: list[str] = []
        note = getattr(model, "fallback_note", None)
        if note:
            warnings_list.append(note)
        model_rate = self.manifest.sample_rate_hz
        rate = info.rate_hz
        resampled_from_hz: int | None = None
        if rate != model_rate:
            if not cfg.allow_resample:
                raise ValueError(
                    f"Model requires {model_rate} Hz; input is {rate} Hz "
                    "(set allow_resample=True to resample)."
                )
            resampled_from_hz = rate
            warnings_list.append(
                f"Resampled input from {rate} Hz to {model_rate} Hz for model inference "
                "(band-limited sinc) and back."
            )
        downmix = info.channels == 2 and cfg.stereo_mode == "explicit_downmix_mono"
        if downmix:
            warnings_list.append(
                "Stereo input explicitly downmixed to mono (stereo_mode='explicit_downmix_mono')."
            )
        out_channels = 1 if downmix else info.channels
        n = span.frames
        full_scale = _PCM16_FULL_SCALE

        handle = wave.open(str(source_path), "rb")

        def read_dry(a: int, b: int) -> np.ndarray:
            """Dry samples [a, b) of the span, all output channels, full scale 1.0."""
            out = np.zeros((b - a, out_channels), dtype=np.float64)
            lo, hi = max(a, 0), min(b, n)
            if hi > lo:
                handle.setpos(span.start_frame + lo)
                raw = handle.readframes(hi - lo)
                block = pcm_block(raw, info.channels, info.sample_width) / full_scale
                if downmix:
                    block = 0.5 * (block[:, :1] + block[:, 1:2])
                out[lo - a : hi - a] = block
            return out

        atten = cfg.attenuation_limit_db
        provider_used = getattr(model, "provider", cfg.provider)
        try:
            with tempfile.TemporaryDirectory(prefix="oar-voice-", ignore_cleanup_errors=True) as tmp:
                spools: list[np.ndarray] = []
                for ch in range(out_channels):
                    check_cancelled()

                    def read_ch(a: int, b: int, ch: int = ch) -> np.ndarray:
                        return read_dry(a, b)[:, ch]

                    if resampled_from_hz is not None:
                        n_model = resample.output_length(n, rate, model_rate)

                        def model_in(a: int, b: int, read_ch=read_ch) -> np.ndarray:
                            return resample.resample_range(read_ch, rate, model_rate, a, b)
                    else:
                        n_model = n
                        model_in = read_ch

                    def progress(p: float, ch: int = ch) -> None:
                        emit("voice_model", 0.9 * (ch + p) / out_channels)

                    wet_path = Path(tmp) / f"wet{ch}.f32"
                    with wet_path.open("wb") as spool:
                        for block in dfn.enhance_iter(
                            model, model_in, n_samples=n_model, atten_lim_db=atten,
                            is_cancelled=lambda: _raises(check_cancelled),
                            on_progress=progress,
                        ):
                            _write_finite(spool, block)
                    wet = _Spool(wet_path, n_model)
                    if resampled_from_hz is not None:
                        back_path = Path(tmp) / f"back{ch}.f32"
                        with back_path.open("wb") as spool:
                            for a in range(0, n, 1 << 18):
                                check_cancelled()
                                b = min(n, a + (1 << 18))
                                _write_finite(spool, resample.resample_range(wet.read, model_rate, rate, a, b))
                        wet = _Spool(back_path, n)
                    spools.append(wet)

                return self._publish_native(
                    source_path, info, span, cfg, resolved_outputs, fp_before, emit,
                    check_cancelled, return_samples, read_dry, spools, out_channels,
                    provider_used, resampled_from_hz, warnings_list,
                )
        finally:
            handle.close()

    def _publish_native(
        self, source_path, info, span, cfg, resolved_outputs, fp_before, emit,
        check_cancelled, return_samples, read_dry, spools, out_channels,
        provider_used, resampled_from_hz, warnings_list,
    ) -> VoiceProcessResult:
        n = span.frames
        dry_wet = cfg.dry_wet
        width = info.sample_width
        step = DEFAULT_BLOCK_FRAMES

        def mixed(a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
            dry = read_dry(a, b)
            wet = np.stack([s.read(a, b) for s in spools], axis=1)
            treated = dry_wet * wet + (1.0 - dry_wet) * dry
            return treated, dry - treated

        def check_publication() -> None:
            check_cancelled()
            if SourceFingerprint.from_path(source_path) != fp_before:
                raise ValueError("Source WAV changed during voice processing.")

        output_paths_out: dict[str, Path] = {}
        output_hashes: dict[str, str] = {}
        clipped_total = 0
        if resolved_outputs:
            written: list[Path] = []
            try:
                for out_name, dest in resolved_outputs.items():
                    index = 0 if out_name == "treated" else 1

                    def chunks(index: int = index):
                        nonlocal clipped_total
                        for a in range(0, n, step):
                            check_cancelled()
                            values = mixed(a, min(n, a + step))[index] * _PCM16_FULL_SCALE
                            data, clipped = quantize_pcm(values.reshape(-1), width)
                            clipped_total += clipped
                            yield data

                    output_hashes[out_name] = write_wav_atomic(
                        dest, info.rate_hz, out_channels, chunks(),
                        before_publish=check_publication, sample_width=width,
                    )
                    written.append(dest)
                    output_paths_out[out_name] = dest
                check_publication()
            except BaseException:
                for path in written:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise
            if clipped_total:
                warnings_list.append(
                    f"Clipped {clipped_total} sample(s) during {8 * width}-bit PCM quantization."
                )
        else:
            check_publication()
        emit("voice_model", 1.0)

        treated_float = residual_float = None
        if return_samples:
            treated, residual = mixed(0, n)
            treated_float = tuple(array("d", treated[:, c].tobytes()) for c in range(out_channels))
            residual_float = tuple(array("d", residual[:, c].tobytes()) for c in range(out_channels))

        return VoiceProcessResult(
            source=source_path,
            span=span,
            rate_hz=info.rate_hz,
            channels=out_channels,
            frames=n,
            backend="model",
            provider_used=provider_used,
            fallback_reason=None,
            stereo_mode=cfg.stereo_mode,
            resampled_from_hz=resampled_from_hz,
            output_paths=output_paths_out,
            output_hashes=output_hashes,
            treated_float=treated_float,
            residual_float=residual_float,
            warnings=tuple(warnings_list),
        )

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
        fp_before = SourceFingerprint.from_path(source_path)
        if span is not None and not isinstance(span, SampleSpan):
            raise ValueError("span must be a SampleSpan or None.")
        target_span = SampleSpan(0, info.frames) if span is None else span
        target_span.validate_for(info.frames)
        if target_span.frames <= 0:
            raise ValueError("Voice processing span must be non-empty.")

        resolved_outputs = _validate_output_paths(output_paths)
        if self._runner is None and self.manifest.model_id in _NATIVE_ENGINES:
            model, unavailable_err = self._resolve_native(cfg)
            if model is not None:
                return self._process_native(
                    model, source_path, info, target_span, cfg, resolved_outputs,
                    fp_before, _emit, _check_cancelled, return_samples,
                )
            runner = None
        else:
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

        if info.sample_width != 2:
            # Refuse instead of silently writing a 16-bit result from a deeper source.
            raise ValueError("Generic voice model runners support 16-bit PCM sources only.")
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


class _Spool:
    """Random access to a float32 spool file without keeping it mapped or open.

    Reads outside ``[0, length)`` are zero, as resampling and mixing expect.
    """

    def __init__(self, path: Path, length: int) -> None:
        self.path = path
        self.length = length

    def read(self, a: int, b: int) -> np.ndarray:
        out = np.zeros(b - a, dtype=np.float64)
        lo, hi = max(a, 0), min(b, self.length)
        if hi > lo:
            out[lo - a : hi - a] = np.fromfile(self.path, dtype="<f4", count=hi - lo, offset=4 * lo)
        return out


def _write_finite(spool: Any, block: np.ndarray) -> None:
    data = np.asarray(block, dtype="<f4")
    if not np.all(np.isfinite(data)):
        raise ValueError("Model produced non-finite samples (NaN/Inf).")
    spool.write(data.tobytes())


def _raises(check: Callable[[], None]) -> bool:
    """Adapt a raising cancellation check to a boolean ``is_cancelled`` callback."""
    check()
    return False


def _load_deepfilternet3(artifact: Path, provider: str) -> Any:
    from oar.backends.deepfilternet import DeepFilterNet3Model

    return DeepFilterNet3Model(artifact, provider)


_NATIVE_ENGINES: dict[str, Callable[[Path, str], Any]] = {
    "deepfilternet3-cpu": _load_deepfilternet3,
}
