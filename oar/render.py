"""Non-destructive STFT render engine, spectral operations, and atomic WAV export."""
from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import tempfile
from typing import Any
import wave

from oar.audio_io import (
    DEFAULT_BLOCK_FRAMES,
    SUPPORTED_SAMPLE_WIDTHS,
    _publish_without_overwrite,
    probe,
    read_blocks,
)
import numpy as np

from oar.dsp import (
    BandGainStage,
    ChannelChain,
    DenoiseStage,
    half_spectrum,
    pcm_block,
    quantize_pcm,
    smooth_box_weights,
    stream_stft,
)
from oar.mastering.dither import DITHER_MODES, make_dither
from oar.profile import NoiseProfile
from oar.spectral import SourceFingerprint, StftConfig
from oar.timeline import AudioInfo, FrequencyBand, SampleSpan

_VALID_OUTPUTS = frozenset({"treated", "residual"})
DEFAULT_RENDER_MEMORY_BUDGET = 512 * 1024 * 1024


class RenderCancelled(Exception):
    """Raised when an in-progress render is cancelled by the caller."""


def _validate_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return float(value)


def _validate_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    return value


def _validate_channels(channels: tuple[int, ...] | None, name: str = "channels") -> None:
    if channels is None:
        return
    if not isinstance(channels, tuple):
        raise ValueError(f"{name} must be a tuple of non-negative integers or None.")
    if len(channels) == 0:
        raise ValueError(f"{name} must be non-empty when specified.")
    seen: set[int] = set()
    for ch in channels:
        _validate_int(ch, name)
        if ch < 0:
            raise ValueError(f"{name} indices must be non-negative.")
        if ch in seen:
            raise ValueError(f"{name} must not contain duplicate indices.")
        seen.add(ch)


def _parse_channels(raw: Any) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ValueError("channels must be a list of integers or None.")
    return tuple(raw)


@dataclass(frozen=True)
class ProfileDenoiseOp:
    """Spectral subtraction operation driven by a learned NoiseProfile."""

    profile_id: str
    limit_db: float = 12.0
    channels: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise ValueError("profile_id must be a non-empty string.")
        limit = _validate_real(self.limit_db, "limit_db")
        if not (0.0 < limit <= 30.0):
            raise ValueError("limit_db must satisfy 0 < limit_db <= 30.")
        _validate_channels(self.channels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "profile_denoise",
            "profile_id": self.profile_id,
            "limit_db": float(self.limit_db),
            "channels": list(self.channels) if self.channels is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProfileDenoiseOp:
        if not isinstance(data, Mapping):
            raise ValueError("ProfileDenoiseOp data must be a mapping.")
        if data.get("type") != "profile_denoise":
            raise ValueError("Expected operation type 'profile_denoise'.")
        if "profile_id" not in data:
            raise ValueError("ProfileDenoiseOp requires 'profile_id'.")
        return cls(
            profile_id=data["profile_id"],
            limit_db=data.get("limit_db", 12.0),
            channels=_parse_channels(data.get("channels")),
        )


@dataclass(frozen=True)
class SpectralGainOp:
    """Time-frequency localized gain adjustment with raised-cosine tapers."""

    span: SampleSpan
    band: FrequencyBand
    gain_db: float
    channels: tuple[int, ...] | None = None
    fade_frames: int = 512
    fade_hz: float = 50.0

    def __post_init__(self) -> None:
        if not isinstance(self.span, SampleSpan):
            raise ValueError("span must be a SampleSpan.")
        if self.span.frames <= 0:
            raise ValueError("SpectralGainOp span must be non-empty.")
        if not isinstance(self.band, FrequencyBand):
            raise ValueError("band must be a FrequencyBand.")
        gain = _validate_real(self.gain_db, "gain_db")
        if not (-60.0 <= gain <= 24.0):
            raise ValueError("gain_db must satisfy -60.0 <= gain_db <= 24.0.")
        _validate_channels(self.channels)
        fade_f = _validate_int(self.fade_frames, "fade_frames")
        if fade_f < 0:
            raise ValueError("fade_frames must be non-negative.")
        fade_h = _validate_real(self.fade_hz, "fade_hz")
        if fade_h < 0.0:
            raise ValueError("fade_hz must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "spectral_gain",
            "span": {
                "start_frame": self.span.start_frame,
                "end_frame": self.span.end_frame,
            },
            "band": {
                "low_hz": float(self.band.low_hz),
                "high_hz": float(self.band.high_hz),
            },
            "gain_db": float(self.gain_db),
            "channels": list(self.channels) if self.channels is not None else None,
            "fade_frames": self.fade_frames,
            "fade_hz": float(self.fade_hz),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpectralGainOp:
        if not isinstance(data, Mapping):
            raise ValueError("SpectralGainOp data must be a mapping.")
        if data.get("type") != "spectral_gain":
            raise ValueError("Expected operation type 'spectral_gain'.")
        if "span" not in data or "band" not in data or "gain_db" not in data:
            raise ValueError("SpectralGainOp requires 'span', 'band', and 'gain_db'.")

        span_raw = data["span"]
        if isinstance(span_raw, Mapping):
            span = SampleSpan(span_raw.get("start_frame"), span_raw.get("end_frame"))
        elif isinstance(span_raw, (list, tuple)) and len(span_raw) == 2:
            span = SampleSpan(span_raw[0], span_raw[1])
        else:
            raise ValueError("SpectralGainOp 'span' must be a mapping or 2-element sequence.")

        band_raw = data["band"]
        if isinstance(band_raw, Mapping):
            band = FrequencyBand(band_raw.get("low_hz"), band_raw.get("high_hz"))
        elif isinstance(band_raw, (list, tuple)) and len(band_raw) == 2:
            band = FrequencyBand(band_raw[0], band_raw[1])
        else:
            raise ValueError("SpectralGainOp 'band' must be a mapping or 2-element sequence.")

        return cls(
            span=span,
            band=band,
            gain_db=data["gain_db"],
            channels=_parse_channels(data.get("channels")),
            fade_frames=data.get("fade_frames", 512),
            fade_hz=data.get("fade_hz", 50.0),
        )


RenderOperation = ProfileDenoiseOp | SpectralGainOp


@dataclass(frozen=True)
class RenderRequest:
    """Complete immutable specification for a non-destructive STFT render."""

    source: Path
    span: SampleSpan | None = None
    operations: tuple[RenderOperation, ...] = ()
    outputs: tuple[str, ...] = ("treated",)
    output_paths: dict[str, Path] | None = None
    profiles: dict[str, NoiseProfile] | None = None
    config: StftConfig = StftConfig()
    expected_fingerprint: SourceFingerprint | None = None
    block_frames: int = DEFAULT_BLOCK_FRAMES
    channels: tuple[int, ...] | None = None
    max_working_bytes: int = DEFAULT_RENDER_MEMORY_BUDGET
    # Output bytes per sample; None keeps the source depth (exports). Use 2 for previews.
    sample_width: int | None = None
    # "auto": TPDF dither only when sample_width is below the source depth; "off": plain rounding.
    dither: str = "auto"

    def __post_init__(self) -> None:
        if isinstance(self.source, str):
            object.__setattr__(self, "source", Path(self.source))
        elif not isinstance(self.source, Path):
            raise ValueError("source must be a Path.")
        if self.span is not None and not isinstance(self.span, SampleSpan):
            raise ValueError("span must be a SampleSpan or None.")
        _validate_channels(self.channels)
        if not isinstance(self.operations, tuple):
            raise ValueError("operations must be a tuple.")
        for op in self.operations:
            if not isinstance(op, (ProfileDenoiseOp, SpectralGainOp)):
                raise ValueError(f"Unsupported operation type: {type(op).__name__}.")
        if not isinstance(self.outputs, tuple) or len(self.outputs) == 0:
            raise ValueError("outputs must be a non-empty tuple.")
        seen_outputs: set[str] = set()
        for out_name in self.outputs:
            if out_name not in _VALID_OUTPUTS:
                raise ValueError(f"Unknown render output: {out_name!r}.")
            if out_name in seen_outputs:
                raise ValueError(f"Duplicate render output: {out_name!r}.")
            seen_outputs.add(out_name)
        if not isinstance(self.config, StftConfig):
            raise ValueError("config must be a StftConfig.")
        block_f = _validate_int(self.block_frames, "block_frames")
        if block_f <= 0:
            raise ValueError("block_frames must be a positive integer.")
        budget = _validate_int(self.max_working_bytes, "max_working_bytes")
        if budget <= 0:
            raise ValueError("max_working_bytes must be a positive integer.")
        if self.sample_width is not None and self.sample_width not in SUPPORTED_SAMPLE_WIDTHS:
            raise ValueError("sample_width must be None, 2, 3 or 4.")
        if self.dither not in DITHER_MODES:
            raise ValueError(f"dither must be one of {DITHER_MODES}.")


@dataclass(frozen=True)
class RenderResult:
    """Outputs, integrity digests, and diagnostics produced by a render."""

    source: Path
    span: SampleSpan
    rate_hz: int
    channels: int
    frames: int
    duration_s: float
    output_paths: dict[str, Path]
    output_hashes: dict[str, str]
    clipped_samples: int
    treated_float: tuple[array, ...] | None = None
    residual_float: tuple[array, ...] | None = None
    warnings: tuple[str, ...] = ()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_wav_atomic(
    dest: Path | str,
    rate_hz: int,
    channels: int,
    pcm16_chunks: Iterable[bytes],
    *,
    before_publish: Callable[[], None] | None = None,
    sample_width: int = 2,
) -> str:
    """Atomically write a mono or stereo integer PCM WAV without overwriting existing files.

    Returns the lowercase SHA-256 hex digest of the written WAV file.
    """
    _validate_int(rate_hz, "rate_hz")
    if rate_hz <= 0:
        raise ValueError("rate_hz must be a positive integer.")
    _validate_int(channels, "channels")
    if channels not in (1, 2):
        raise ValueError("channels must be 1 or 2.")

    dest_path = Path(dest)
    if os.path.lexists(dest_path):
        raise ValueError("Output already exists.")

    parent = dest_path.parent
    if parent.exists() and not parent.is_dir():
        raise ValueError("Output parent path is not a directory.")

    created_dir = not parent.exists()
    parent.mkdir(parents=True, exist_ok=True)

    if sample_width not in SUPPORTED_SAMPLE_WIDTHS:
        raise ValueError("sample_width must be 2, 3 or 4.")
    frame_bytes = channels * sample_width
    temp_paths: list[Path] = []
    published: list[Path] = []
    tmp_file = None
    wav_handle = None
    try:
        tmp_file = tempfile.NamedTemporaryFile(
            dir=parent,
            prefix=".oar-render-",
            suffix=".tmp",
            delete=False,
        )
        temp_path = Path(tmp_file.name)
        temp_paths.append(temp_path)

        wav_handle = wave.open(tmp_file, "wb")
        wav_handle.setparams((channels, sample_width, rate_hz, 0, "NONE", ""))
        for chunk in pcm16_chunks:
            if len(chunk) % frame_bytes != 0:
                raise ValueError("PCM chunk length is not aligned to frame size.")
            if chunk:
                wav_handle.writeframesraw(chunk)

        wav_handle.close()
        wav_handle = None
        tmp_file.close()
        tmp_file = None

        sha256_hex = _sha256_file(temp_path)
        if before_publish is not None:
            before_publish()
        _publish_without_overwrite(temp_path, dest_path, published, temp_paths)
        return sha256_hex
    except BaseException:
        for handle in (wav_handle, tmp_file):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
        for path in temp_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        for path in published:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        if created_dir:
            try:
                parent.rmdir()
            except OSError:
                pass
        raise


def _smooth_box_weight(x: float, lo: float, hi: float, fade: float) -> float:
    """Raised-cosine box weight equal to 1.0 inside [lo, hi] and tapering over `fade` outside."""
    if lo <= x <= hi:
        return 1.0
    if fade <= 0.0:
        return 0.0
    if x < lo:
        dist = lo - x
        if dist >= fade:
            return 0.0
        return 0.5 + 0.5 * math.cos(math.pi * dist / fade)
    dist = x - hi
    if dist >= fade:
        return 0.0
    return 0.5 + 0.5 * math.cos(math.pi * dist / fade)


def _profile_power_for_channel(profile: NoiseProfile, channel: int, fft_size: int) -> tuple[float, ...]:
    """Return full-length (`fft_size`) power spectrum for a channel from a NoiseProfile."""
    if hasattr(profile, "channel_power"):
        bins = tuple(profile.channel_power(channel))
    elif hasattr(profile, "power_bins"):
        bins = tuple(profile.power_bins[channel])
    elif hasattr(profile, "channel_powers"):
        bins = tuple(profile.channel_powers[channel])
    else:
        raise ValueError("Unsupported NoiseProfile representation.")

    if len(bins) == fft_size:
        return bins
    if len(bins) == fft_size // 2 + 1:
        # Mirror positive-frequency bins [0 .. N/2] to full complex FFT layout [0 .. N-1].
        return bins + tuple(bins[fft_size - k] for k in range(fft_size // 2 + 1, fft_size))
    raise ValueError(
        f"NoiseProfile bin count ({len(bins)}) does not match fft_size ({fft_size})."
    )


def _quantize_outputs(values: np.ndarray, sample_width: int) -> tuple[bytes, int]:
    """Quantize (frames, channels) float samples in 16-bit units to interleaved PCM bytes."""
    return quantize_pcm(values, sample_width)


def _iter_pcm_chunks(data: bytes, chunk_bytes: int) -> Iterable[bytes]:
    """Yield frame-aligned chunks of interleaved PCM bytes."""
    for start in range(0, len(data), chunk_bytes):
        yield data[start:start + chunk_bytes]


def _build_chains(request, info, output_channels, size: int) -> list[ChannelChain]:
    """Translate render operations into per-channel numpy spectral chains."""
    freqs = np.arange(size // 2 + 1, dtype=np.float64) * info.rate_hz / size
    chains: list[ChannelChain] = []
    for ch in output_channels:
        stages: list[DenoiseStage | BandGainStage] = []
        for op in request.operations:
            if op.channels is not None and ch not in op.channels:
                continue
            if isinstance(op, ProfileDenoiseOp):
                power = _profile_power_for_channel(request.profiles[op.profile_id], ch, size)
                stages.append(DenoiseStage(half_spectrum(power, size), 10.0 ** (-op.limit_db / 20.0)))
            elif isinstance(op, SpectralGainOp) and op.gain_db != 0.0:
                stages.append(BandGainStage(
                    smooth_box_weights(freqs, op.band.low_hz, op.band.high_hz, op.fade_hz),
                    op.gain_db, float(op.span.start_frame), float(op.span.end_frame),
                    float(op.fade_frames)))
        chains.append(ChannelChain(stages))
    return chains


def _run_chains(request, info, output_channels, ctx_start, ctx_end, check, progress):
    """Stream (start, treated, original) chunks over the render context."""
    size, hop = request.config.fft_size, request.config.hop_size
    blocks = (pcm_block(block.raw, info.channels, info.sample_width)
              for block in read_blocks(request.source, SampleSpan(ctx_start, ctx_end), request.block_frames))
    return stream_stft(blocks, _build_chains(request, info, output_channels, size), list(output_channels),
                       ctx_start, ctx_end, size, hop, check=check, progress=progress)


def _stream_dsp(request, info, span, output_channels, paths, ctx_start, ctx_end,
                check, emit, out_width=2):
    """Render with bounded memory, spooling interleaved PCM16 per output before publication."""
    clipped = 0
    n_out = len(output_channels)
    parent = next(iter(paths.values())).parent
    existed = parent.exists()
    parent.mkdir(parents=True, exist_ok=True)

    def progress(done: int, total: int) -> None:
        if total:
            emit(0.85 * done / total)

    dithers = {name: make_dither(request.dither, info.sample_width, out_width, stream=name)
               for name in request.outputs}
    try:
        with tempfile.TemporaryDirectory(prefix='.oar-dsp-', dir=parent) as temp_dir:
            spool = {name: Path(temp_dir) / f'{name}.pcm' for name in request.outputs}
            files = {}
            try:
                for name, path in spool.items():
                    files[name] = open(path, 'wb')
                for start, treated, original in _run_chains(
                        request, info, output_channels, ctx_start, ctx_end, check, progress):
                    lo = max(start, span.start_frame)
                    hi = min(start + treated.shape[0], span.end_frame)
                    if lo >= hi:
                        continue
                    t = treated[lo - start:hi - start]
                    for name in request.outputs:
                        values = t if name == 'treated' else original[lo - start:hi - start] - t
                        if dithers[name] is not None:
                            values = dithers[name].apply(values)
                        pcm, count = quantize_pcm(values, out_width)
                        clipped += count
                        files[name].write(pcm)
            finally:
                for handle in files.values():
                    handle.close()
            check()
            frame_bytes = out_width * n_out
            for path in spool.values():
                if path.stat().st_size != span.frames * frame_bytes:
                    raise ValueError("Truncated WAV data during render.")
            result_paths, hashes, published = {}, {}, []
            try:
                for name, dest in paths.items():
                    def chunks(source=spool[name]):
                        with open(source, 'rb') as handle:
                            while True:
                                check()
                                data = handle.read(request.block_frames * frame_bytes)
                                if not data:
                                    break
                                yield data
                    hashes[name] = write_wav_atomic(dest, info.rate_hz, n_out, chunks(), before_publish=check,
                                                    sample_width=out_width)
                    published.append(dest)
                    result_paths[name] = dest
                emit(1.0)
                check()
            except BaseException:
                for path in published:
                    path.unlink(missing_ok=True)
                raise
            warnings = ((f'Clipped {clipped} sample(s) during {8 * out_width}-bit PCM quantization.',)
                        if clipped else ())
            return RenderResult(Path(request.source), span, info.rate_hz, n_out, span.frames,
                                span.frames/info.rate_hz, result_paths, hashes, clipped, warnings=warnings)
    finally:
        if not existed:
            try:
                parent.rmdir()
            except OSError:
                pass


def render(
    request: RenderRequest,
    *,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    return_samples: bool = False,
) -> RenderResult:
    """Execute a non-destructive STFT render pipeline and optionally write WAV outputs."""

    def _check_cancelled() -> None:
        if is_cancelled is not None and is_cancelled():
            raise RenderCancelled("Render cancelled.")

    def _emit(progress: float) -> None:
        if on_event is not None:
            on_event({"stage": "render", "progress": max(0.0, min(1.0, progress))})

    _check_cancelled()

    source = Path(request.source)
    info: AudioInfo = probe(source)
    output_channels = request.channels if request.channels is not None else tuple(range(info.channels))
    out_width = request.sample_width or info.sample_width
    if any(channel >= info.channels for channel in output_channels):
        raise ValueError("Render channel out of range for source.")
    fp_before = SourceFingerprint.from_path(source)
    if request.expected_fingerprint is not None and fp_before != request.expected_fingerprint:
        raise ValueError("Source WAV changed before render.")

    span = SampleSpan(0, info.frames) if request.span is None else request.span
    span.validate_for(info.frames)
    if span.frames <= 0:
        raise ValueError("Render span must be non-empty.")

    cfg = request.config
    size = cfg.fft_size
    hop = cfg.hop_size

    # Validate all operations up front before touching audio or output files.
    for op in request.operations:
        if op.channels is not None:
            for ch in op.channels:
                if not (0 <= ch < info.channels):
                    raise ValueError(
                        f"Channel {ch} out of range for {info.channels} channel(s)."
                    )
        if isinstance(op, ProfileDenoiseOp):
            if request.profiles is None or op.profile_id not in request.profiles:
                raise ValueError(f"Unknown noise profile: {op.profile_id!r}.")
            profile = request.profiles[op.profile_id]
            profile.validate_compatible(info, cfg)
        elif isinstance(op, SpectralGainOp):
            op.span.validate_for(info.frames)
            op.band.validate_for(info.rate_hz)

    # Pre-validate output paths before heavy DSP starts.
    resolved_output_paths: dict[str, Path] | None = None
    if request.output_paths is not None:
        resolved_output_paths = {}
        seen_dests: set[Path] = set()
        for out_name in request.outputs:
            if out_name not in request.output_paths:
                raise ValueError(f"Missing output path for {out_name!r}.")
            dest_path = Path(request.output_paths[out_name])
            resolved_dest = dest_path.resolve()
            if resolved_dest in seen_dests:
                raise ValueError("Duplicate output paths are not allowed.")
            seen_dests.add(resolved_dest)
            if os.path.lexists(dest_path):
                raise ValueError("Output already exists.")
            if dest_path.parent.exists() and not dest_path.parent.is_dir():
                raise ValueError("Output parent path is not a directory.")
            resolved_output_paths[out_name] = dest_path

    _emit(0.0)

    # Identity exports do not require an STFT: stream source PCM directly and
    # synthesize the zero residual, retaining the same publication safeguards.
    # return_samples intentionally keeps the existing in-memory contract.
    ctx_start = max(0, ((span.start_frame - size) // hop) * hop)
    # Denoising has recursive mask state. Reconstruct it from the same global
    # starting frame as a full render before trimming a selected interval.
    if any(isinstance(op, ProfileDenoiseOp) for op in request.operations):
        ctx_start = 0
    ctx_end = min(info.frames, span.end_frame + size)
    n_ctx = ctx_end - ctx_start
    array_bytes = (n_ctx * (2 * info.channels + 16)
                   + span.frames * (16 * info.channels + 2 * len(output_channels) * len(request.outputs)))
    fft_bytes = size * (512 + 64 * len(request.operations))
    block_bytes = request.block_frames * info.channels * 8
    estimated_bytes = 2 * (array_bytes + fft_bytes + block_bytes) + 1024 * 1024
    if (not request.operations and resolved_output_paths is not None and not return_samples
            and estimated_bytes > request.max_working_bytes):
        estimated_bytes = 1024 * 1024 + request.block_frames * info.channels * 16
        if estimated_bytes > request.max_working_bytes:
            raise ValueError(
                f"Estimated render memory {estimated_bytes} bytes exceeds memory budget "
                f"{request.max_working_bytes} bytes; choose a smaller block size."
            )

        def check_publication() -> None:
            _check_cancelled()
            if SourceFingerprint.from_path(source) != fp_before:
                raise ValueError("Source WAV changed during render.")

        processed_frames = 0
        def chunks(name: str) -> Iterable[bytes]:
            nonlocal processed_frames
            dither = make_dither(request.dither, info.sample_width, out_width, stream=name)
            for block in read_blocks(source, span=span, block_frames=request.block_frames):
                check_publication()
                processed_frames += block.frames
                _emit(0.95 * processed_frames / (span.frames * len(request.outputs)))
                if name == "residual":
                    yield bytes(block.frames * len(output_channels) * out_width)
                elif output_channels == tuple(range(info.channels)) and out_width == info.sample_width:
                    yield block.raw
                else:
                    samples = pcm_block(block.raw, info.channels, info.sample_width)[:, list(output_channels)]
                    if dither is not None:
                        samples = dither.apply(samples)
                    yield quantize_pcm(samples, out_width)[0]

        output_paths: dict[str, Path] = {}
        output_hashes: dict[str, str] = {}
        written: list[Path] = []
        try:
            for name in request.outputs:
                check_publication()
                dest = resolved_output_paths[name]
                output_hashes[name] = write_wav_atomic(
                    dest, info.rate_hz, len(output_channels), chunks(name),
                    before_publish=check_publication, sample_width=out_width,
                )
                written.append(dest)
                output_paths[name] = dest
            _emit(1.0)
            check_publication()
        except BaseException:
            for path in written:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        return RenderResult(
            source=source, span=span, rate_hz=info.rate_hz,
            channels=len(output_channels), frames=span.frames,
            duration_s=span.frames / info.rate_hz, output_paths=output_paths,
            output_hashes=output_hashes, clipped_samples=0,
        )

    # Read context-padded source span once via bounded block streaming.
    # This conservative estimate protects against unbounded whole-span arrays;
    # it is not an OS-enforced RSS limit or a substitute for streaming DSP.
    if estimated_bytes > request.max_working_bytes:
        if request.operations and resolved_output_paths is not None and not return_samples:
            streaming_bytes = 1024 * 1024 + fft_bytes + block_bytes * 4
            if streaming_bytes <= request.max_working_bytes:
                def check_stream():
                    _check_cancelled()
                    if SourceFingerprint.from_path(source) != fp_before:
                        raise ValueError("Source WAV changed during render.")
                return _stream_dsp(request, info, span, output_channels, resolved_output_paths,
                                   ctx_start, ctx_end, check_stream, _emit, out_width)
        raise ValueError(
            f"Estimated render memory {estimated_bytes} bytes exceeds memory budget "
            f"{request.max_working_bytes} bytes; select a shorter interval."
        )

    treated_parts: list[np.ndarray] = []
    residual_parts: list[np.ndarray] = []

    def _progress(done: int, total: int) -> None:
        if on_event is not None and total > 0:
            _emit(0.95 * done / total)

    for start, treated, original in _run_chains(
        request, info, output_channels, ctx_start, ctx_end, _check_cancelled, _progress
    ):
        lo = max(start, span.start_frame)
        hi = min(start + treated.shape[0], span.end_frame)
        if lo < hi:
            t = treated[lo - start : hi - start]
            treated_parts.append(t)
            residual_parts.append(original[lo - start : hi - start] - t)
    treated_all = np.concatenate(treated_parts) if treated_parts else np.zeros((0, len(output_channels)))
    residual_all = np.concatenate(residual_parts) if residual_parts else np.zeros((0, len(output_channels)))
    if treated_all.shape[0] != span.frames:
        raise ValueError("Truncated WAV data during render.")

    def _to_array(column: np.ndarray) -> array:
        out = array("d")
        out.frombytes(np.ascontiguousarray(column, dtype=np.float64).tobytes())
        return out

    _check_cancelled()

    if SourceFingerprint.from_path(source) != fp_before:
        raise ValueError("Source WAV changed during render.")

    treated_tuple = tuple(_to_array(treated_all[:, i]) for i in range(len(output_channels)))
    residual_tuple = tuple(_to_array(residual_all[:, i]) for i in range(len(output_channels)))

    clipped_samples = 0
    quantized_outputs: dict[str, bytes] = {}
    for out_name in request.outputs:
        values = treated_all if out_name == "treated" else residual_all
        dither = make_dither(request.dither, info.sample_width, out_width, stream=out_name)
        if dither is not None:
            values = dither.apply(values)
        pcm, clipped = _quantize_outputs(values, out_width)
        quantized_outputs[out_name] = pcm
        clipped_samples += clipped
        _check_cancelled()

    warnings_list: list[str] = []
    if clipped_samples > 0:
        warnings_list.append(
            f"Clipped {clipped_samples} sample(s) during {8 * out_width}-bit PCM quantization."
        )

    output_paths_out: dict[str, Path] = {}
    output_hashes: dict[str, str] = {}
    def _check_publication() -> None:
        _check_cancelled()
        if SourceFingerprint.from_path(source) != fp_before:
            raise ValueError("Source WAV changed during render.")

    def _checked_chunks(chunks: Iterable[bytes]) -> Iterable[bytes]:
        for chunk in chunks:
            _check_cancelled()
            yield chunk

    if resolved_output_paths is not None:
        written_paths: list[Path] = []
        try:
            for out_name in request.outputs:
                _check_cancelled()
                dest_path = resolved_output_paths[out_name]
                chunks = _iter_pcm_chunks(
                    quantized_outputs[out_name],
                    request.block_frames * len(output_channels) * out_width,
                )
                sha_hex = write_wav_atomic(
                    dest_path, info.rate_hz, len(output_channels), _checked_chunks(chunks),
                    before_publish=_check_publication, sample_width=out_width,
                )
                written_paths.append(dest_path)
                output_paths_out[out_name] = dest_path
                output_hashes[out_name] = sha_hex
            _emit(1.0)
            _check_publication()
        except BaseException:
            for path in written_paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    else:
        _emit(1.0)
        _check_publication()

    return RenderResult(
        source=source,
        span=span,
        rate_hz=info.rate_hz,
        channels=len(output_channels),
        frames=span.frames,
        duration_s=span.frames / info.rate_hz,
        output_paths=output_paths_out,
        output_hashes=output_hashes,
        clipped_samples=clipped_samples,
        treated_float=treated_tuple if return_samples else None,
        residual_float=residual_tuple if return_samples else None,
        warnings=tuple(warnings_list),
    )
