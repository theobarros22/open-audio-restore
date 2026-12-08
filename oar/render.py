"""Non-destructive STFT render engine, spectral operations, and atomic WAV export."""
from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any
import wave

from oar.audio_io import (
    DEFAULT_BLOCK_FRAMES,
    _publish_without_overwrite,
    probe,
    read_blocks,
)
from oar.profile import NoiseProfile, fft_complex, hann_window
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
) -> str:
    """Atomically write a mono or stereo 16-bit PCM WAV without overwriting existing files.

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

    frame_bytes = channels * 2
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
        wav_handle.setparams((channels, 2, rate_hz, 0, "NONE", ""))
        for chunk in pcm16_chunks:
            if len(chunk) % frame_bytes != 0:
                raise ValueError("PCM16 chunk length is not aligned to frame size.")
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


def _quantize_channels(
    channel_arrays: tuple[array, ...],
) -> tuple[tuple[array, ...], int]:
    """Quantize float64 per-channel arrays to int16, returning (pcm_arrays, clipped_count)."""
    clipped = 0
    out: list[array] = []
    for ch_arr in channel_arrays:
        pcm_arr = array("h")
        append = pcm_arr.append
        for v in ch_arr:
            q = round(v)
            if q < -32768:
                q = -32768
                clipped += 1
            elif q > 32767:
                q = 32767
                clipped += 1
            append(q)
        out.append(pcm_arr)
    return tuple(out), clipped


def _iter_interleaved_pcm16_chunks(
    pcm_channels: tuple[array, ...],
    block_frames: int,
) -> Iterable[bytes]:
    """Yield little-endian interleaved PCM16 byte chunks from per-channel int16 arrays."""
    n_channels = len(pcm_channels)
    n_frames = len(pcm_channels[0])
    needs_swap = sys.byteorder != "little"

    if n_channels == 1:
        mono = pcm_channels[0]
        for start in range(0, n_frames, block_frames):
            chunk = mono[start : start + block_frames]
            if needs_swap:
                chunk.byteswap()
            yield chunk.tobytes()
        return

    left, right = pcm_channels
    for start in range(0, n_frames, block_frames):
        end = min(n_frames, start + block_frames)
        interleaved = array("h", [0]) * ((end - start) * 2)
        interleaved[0::2] = left[start:end]
        interleaved[1::2] = right[start:end]
        if needs_swap:
            interleaved.byteswap()
        yield interleaved.tobytes()


def _stream_dsp(request, info, span, output_channels, paths, ctx_start, ctx_end,
                check, emit):
    """Render STFT using bounded input and overlap-add rings; spool PCM per channel."""
    size, hop = request.config.fft_size, request.config.hop_size
    window = hann_window(size)
    first = ((ctx_start + hop - size) // hop) * hop
    offsets = range(first, ctx_end, hop)
    freqs = [min(k, size-k) * info.rate_hz / size for k in range(size)]
    weights = {i: [_smooth_box_weight(f, op.band.low_hz, op.band.high_hz, op.fade_hz)
                   for f in freqs]
               for i, op in enumerate(request.operations)
               if isinstance(op, SpectralGainOp) and op.gain_db != 0.0}
    clipped = 0
    done = 0
    parent = next(iter(paths.values())).parent
    existed = parent.exists()
    parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix='.oar-dsp-', dir=parent) as temp_dir:
            spool_paths = {}
            for ch in output_channels:
                check()
                files = {}
                try:
                    for name in request.outputs:
                        files[name] = open(Path(temp_dir) / f'{name}-{ch}.pcm', 'wb')
                    spool_paths[ch] = {name: Path(handle.name) for name, handle in files.items()}
                    active = [(i, op) for i, op in enumerate(request.operations)
                              if op.channels is None or ch in op.channels]
                    profiles = {i: (_profile_power_for_channel(request.profiles[op.profile_id], ch, size),
                                    10.0 ** (-op.limit_db / 20.0))
                                for i, op in active if isinstance(op, ProfileDenoiseOp)}
                    previous = {i: None for i in profiles}
                    source_iter = iter(read_blocks(request.source, SampleSpan(ctx_start, ctx_end), request.block_frames))
                    cache = array('h')
                    base = ctx_start
                    loaded = ctx_start
                    ola = array('d', [0.0]) * size
                    norm = array('d', [0.0]) * size
                    for frame_i, off in enumerate(offsets):
                        if frame_i % 16 == 0:
                            check()
                        needed = min(ctx_end, max(ctx_start, off + size))
                        while loaded < needed:
                            block = next(source_iter)
                            data = array('h'); data.frombytes(block.pcm16)
                            if sys.byteorder != 'little':
                                data.byteswap()
                            cache.extend(data[ch::info.channels])
                            loaded += block.frames
                        low = max(0, ctx_start-off)
                        high = min(size, ctx_end-off)
                        if low < high:
                            frame = [0.0] * size
                            for j in range(low, high):
                                frame[j] = cache[off+j-base] * window[j]
                            bins = fft_complex(frame, size)
                            gains = [1.0] * size
                            for i, op in active:
                                if isinstance(op, ProfileDenoiseOp):
                                    powers, minimum = profiles[i]
                                    values = [max(minimum, math.sqrt(max(0.0, 1.0 - 2.1 * noise / max(1e-12, abs(value)**2))))
                                              for value, noise in zip(bins, powers)]
                                    values = [0.025 * values[k-1] + 0.95 * gain + 0.025 * values[(k+1)%size]
                                              for k, gain in enumerate(values)]
                                    old = previous[i]
                                    if old is not None:
                                        values = [v if v >= o else 0.88*v + 0.12*o for v, o in zip(values, old)]
                                    previous[i] = values
                                    for k in range(size):
                                        gains[k] *= values[k]
                                elif op.gain_db != 0.0:
                                    wt = _smooth_box_weight(off+size/2.0, float(op.span.start_frame),
                                                            float(op.span.end_frame), float(op.fade_frames))
                                    if wt > 0:
                                        for k, wf in enumerate(weights[i]):
                                            if wf > 0:
                                                gains[k] *= 10.0 ** (op.gain_db * wt / 20.0 * wf)
                            inv = fft_complex([v.conjugate()*g for v, g in zip(bins, gains)], size)
                            for j in range(low, high):
                                idx = (off+j) % size
                                w = window[j]
                                ola[idx] += inv[j].real * w / size
                                norm[idx] += w*w
                        start, end = max(ctx_start, off), min(ctx_end, off+hop)
                        chunks = {name: array('h') for name in request.outputs}
                        for pos in range(start, max(start, end)):
                            idx = pos % size
                            original = float(cache[pos-base])
                            value = ola[idx] / norm[idx] if norm[idx] > 1e-12 else original
                            if span.start_frame <= pos < span.end_frame:
                                for name in request.outputs:
                                    raw = value if name == 'treated' else original-value
                                    q = round(raw)
                                    if q < -32768 or q > 32767:
                                        clipped += 1
                                    chunks[name].append(max(-32768, min(32767, q)))
                            ola[idx] = norm[idx] = 0.0
                        for name, chunk in chunks.items():
                            if sys.byteorder != 'little':
                                chunk.byteswap()
                            files[name].write(chunk.tobytes())
                        discard = max(0, end-base)
                        if discard:
                            del cache[:discard]
                            base += discard
                        done += 1
                        if frame_i % 32 == 31:
                            emit(0.85 * done / (len(offsets)*len(output_channels)))
                finally:
                    for handle in files.values():
                        handle.close()
            check()
            result_paths, hashes, published = {}, {}, []
            try:
                for name, dest in paths.items():
                    def chunks():
                        handles = [open(spool_paths[ch][name], 'rb') for ch in output_channels]
                        try:
                            while True:
                                check()
                                channel_bytes = [h.read(request.block_frames * 2) for h in handles]
                                if not channel_bytes[0]:
                                    break
                                if len(handles) == 1:
                                    yield channel_bytes[0]
                                else:
                                    a, b = (array('h', raw) for raw in channel_bytes)
                                    mixed = array('h', [0]) * (len(a)*2)
                                    mixed[0::2], mixed[1::2] = a, b
                                    yield mixed.tobytes()
                        finally:
                            for handle in handles:
                                handle.close()
                    hashes[name] = write_wav_atomic(dest, info.rate_hz, len(output_channels), chunks(), before_publish=check)
                    published.append(dest)
                    result_paths[name] = dest
                emit(1.0)
                check()
            except BaseException:
                for path in published:
                    path.unlink(missing_ok=True)
                raise
            warnings = (f'Clipped {clipped} sample(s) during 16-bit PCM quantization.',) if clipped else ()
            return RenderResult(Path(request.source), span, info.rate_hz, len(output_channels), span.frames,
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
            for block in read_blocks(source, span=span, block_frames=request.block_frames):
                check_publication()
                processed_frames += block.frames
                _emit(0.95 * processed_frames / (span.frames * len(request.outputs)))
                if name == "residual":
                    yield bytes(block.frames * len(output_channels) * 2)
                elif output_channels == tuple(range(info.channels)):
                    yield block.pcm16
                else:
                    samples = array("h")
                    samples.frombytes(block.pcm16)
                    selected = array("h")
                    for frame in range(block.frames):
                        for channel in output_channels:
                            selected.append(samples[frame * info.channels + channel])
                    yield selected.tobytes()

        output_paths: dict[str, Path] = {}
        output_hashes: dict[str, str] = {}
        written: list[Path] = []
        try:
            for name in request.outputs:
                check_publication()
                dest = resolved_output_paths[name]
                output_hashes[name] = write_wav_atomic(
                    dest, info.rate_hz, len(output_channels), chunks(name),
                    before_publish=check_publication,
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
                                   ctx_start, ctx_end, check_stream, _emit)
        raise ValueError(
            f"Estimated render memory {estimated_bytes} bytes exceeds memory budget "
            f"{request.max_working_bytes} bytes; select a shorter interval."
        )

    channel_samples = [array("h") for _ in range(info.channels)]
    needs_swap = sys.byteorder != "little"
    for block in read_blocks(
        source,
        span=SampleSpan(ctx_start, ctx_end),
        block_frames=request.block_frames,
    ):
        _check_cancelled()
        if info.channels == 1:
            channel_samples[0].frombytes(block.pcm16)
        else:
            interleaved = array("h")
            interleaved.frombytes(block.pcm16)
            if needs_swap:
                interleaved.byteswap()
            channel_samples[0].extend(interleaved[0::2])
            channel_samples[1].extend(interleaved[1::2])
    if info.channels == 1 and needs_swap:
        channel_samples[0].byteswap()

    window = hann_window(size)
    first_offset = ((ctx_start + hop - size) // hop) * hop
    global_offsets = range(first_offset, ctx_end, hop)
    total_stft_frames = len(global_offsets) * info.channels
    processed_stft_frames = 0

    # Precompute frequency-axis weights for each SpectralGainOp.
    bin_freqs = [min(k, size - k) * info.rate_hz / size for k in range(size)]
    spectral_freq_weights: dict[int, list[float]] = {}
    for op_idx, op in enumerate(request.operations):
        if isinstance(op, SpectralGainOp) and op.gain_db != 0.0:
            lo_hz = op.band.low_hz
            hi_hz = op.band.high_hz
            fade_hz = op.fade_hz
            spectral_freq_weights[op_idx] = [
                _smooth_box_weight(freq, lo_hz, hi_hz, fade_hz) for freq in bin_freqs
            ]

    trim_start = span.start_frame - ctx_start
    trim_end = trim_start + span.frames

    treated_channels: list[array] = []
    residual_channels: list[array] = []

    for ch in range(info.channels):
        _check_cancelled()
        orig_ctx = channel_samples[ch]
        output = array("d", [0.0]) * n_ctx
        normalization = array("d", [0.0]) * n_ctx

        # Prepare per-channel active operations and per-ProfileDenoiseOp temporal state.
        active_ops: list[tuple[int, RenderOperation]] = [
            (op_idx, op)
            for op_idx, op in enumerate(request.operations)
            if op.channels is None or ch in op.channels
        ]
        denoise_profiles: dict[int, tuple[tuple[float, ...], float]] = {}
        denoise_previous: dict[int, list[float] | None] = {}
        for op_idx, op in active_ops:
            if isinstance(op, ProfileDenoiseOp):
                assert request.profiles is not None
                power = _profile_power_for_channel(request.profiles[op.profile_id], ch, size)
                denoise_profiles[op_idx] = (power, 10.0 ** (-op.limit_db / 20.0))
                denoise_previous[op_idx] = None

        half_size = size / 2.0
        for frame_i, global_off in enumerate(global_offsets):
            if (frame_i & 15) == 0:
                _check_cancelled()

            local_off = global_off - ctx_start
            low = max(0, -local_off)
            high = min(size, n_ctx - local_off)
            if low >= high:
                processed_stft_frames += 1
                continue

            frame = [0.0] * size
            for i in range(low, high):
                frame[i] = orig_ctx[local_off + i] * window[i]

            bins = fft_complex(frame, size)
            gains = [1.0] * size

            frame_center = global_off + half_size
            for op_idx, op in active_ops:
                if isinstance(op, ProfileDenoiseOp):
                    power_bins, minimum_gain = denoise_profiles[op_idx]
                    op_gains = [
                        max(
                            minimum_gain,
                            math.sqrt(
                                max(0.0, 1.0 - 2.1 * noise / max(1e-12, abs(value) ** 2))
                            ),
                        )
                        for value, noise in zip(bins, power_bins)
                    ]
                    op_gains = [
                        0.025 * op_gains[i - 1]
                        + 0.95 * gain
                        + 0.025 * op_gains[(i + 1) % size]
                        for i, gain in enumerate(op_gains)
                    ]
                    prev = denoise_previous[op_idx]
                    if prev is not None:
                        op_gains = [
                            gain if gain >= old else 0.88 * gain + 0.12 * old
                            for gain, old in zip(op_gains, prev)
                        ]
                    denoise_previous[op_idx] = op_gains
                    for i in range(size):
                        gains[i] *= op_gains[i]
                elif isinstance(op, SpectralGainOp):
                    if op.gain_db == 0.0:
                        continue
                    w_t = _smooth_box_weight(
                        frame_center,
                        float(op.span.start_frame),
                        float(op.span.end_frame),
                        float(op.fade_frames),
                    )
                    if w_t <= 0.0:
                        continue
                    w_f_list = spectral_freq_weights[op_idx]
                    scaled_db = op.gain_db * w_t / 20.0
                    for k in range(size):
                        w_f = w_f_list[k]
                        if w_f > 0.0:
                            gains[k] *= 10.0 ** (scaled_db * w_f)

            inverted = fft_complex(
                [value.conjugate() * gain for value, gain in zip(bins, gains)],
                size,
            )
            inv_size = 1.0 / size
            for i in range(low, high):
                idx = local_off + i
                w = window[i]
                output[idx] += inverted[i].real * w * inv_size
                normalization[idx] += w * w

            processed_stft_frames += 1
            if on_event is not None and (frame_i & 31) == 31 and total_stft_frames > 0:
                _emit(0.95 * processed_stft_frames / total_stft_frames)

        treated_f = array("d", [0.0]) * span.frames
        residual_f = array("d", [0.0]) * span.frames
        for out_i, j in enumerate(range(trim_start, trim_end)):
            norm = normalization[j]
            orig_val = float(orig_ctx[j])
            t_val = output[j] / norm if norm > 1e-12 else orig_val
            treated_f[out_i] = t_val
            residual_f[out_i] = orig_val - t_val

        treated_channels.append(treated_f)
        residual_channels.append(residual_f)

    _check_cancelled()

    if SourceFingerprint.from_path(source) != fp_before:
        raise ValueError("Source WAV changed during render.")

    treated_tuple = tuple(treated_channels[ch] for ch in output_channels)
    residual_tuple = tuple(residual_channels[ch] for ch in output_channels)

    clipped_samples = 0
    quantized_outputs: dict[str, tuple[array, ...]] = {}
    for out_name in request.outputs:
        ch_arrays = treated_tuple if out_name == "treated" else residual_tuple
        pcm_ch, clipped = _quantize_channels(ch_arrays)
        quantized_outputs[out_name] = pcm_ch
        clipped_samples += clipped

    warnings_list: list[str] = []
    if clipped_samples > 0:
        warnings_list.append(
            f"Clipped {clipped_samples} sample(s) during 16-bit PCM quantization."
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
                chunks = _iter_interleaved_pcm16_chunks(
                    quantized_outputs[out_name],
                    request.block_frames,
                )
                sha_hex = write_wav_atomic(
                    dest_path, info.rate_hz, len(output_channels), _checked_chunks(chunks),
                    before_publish=_check_publication,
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
