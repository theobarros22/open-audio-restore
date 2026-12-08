"""Pure-Python STFT spectrogram engine, LRU tile cache, and PPM renderer."""
from __future__ import annotations

from array import array
import cmath
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
import math
import os
from pathlib import Path
import wave

from oar.audio_io import DEFAULT_BLOCK_FRAMES, probe, read_blocks
from oar.timeline import AudioInfo, SampleSpan

FORMAT_VERSION = 1
DEFAULT_TILE_COLUMNS = 64
_PCM16_FULL_SCALE = 32768.0
_MIN_MAG = 1e-12


def _validate_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")


def _validate_fft_size(fft_size: int) -> None:
    _validate_int(fft_size, "fft_size")
    if fft_size < 64 or (fft_size & (fft_size - 1)) != 0:
        raise ValueError("fft_size must be a power of 2 >= 64.")


@dataclass(frozen=True)
class StftConfig:
    """Configuration for short-time Fourier transform spectrogram analysis."""

    fft_size: int = 2048
    hop_size: int = 512
    window: str = "hann"
    drange_db: float = 85.0

    def __post_init__(self) -> None:
        _validate_fft_size(self.fft_size)
        _validate_int(self.hop_size, "hop_size")
        if not 0 < self.hop_size <= self.fft_size:
            raise ValueError("hop_size must satisfy 0 < hop_size <= fft_size.")
        if self.window != "hann":
            raise ValueError("Only the 'hann' window is supported.")
        if (
            isinstance(self.drange_db, bool)
            or not isinstance(self.drange_db, (int, float))
            or not math.isfinite(self.drange_db)
            or self.drange_db <= 0.0
        ):
            raise ValueError("drange_db must be a positive finite number.")

    @property
    def freq_bins(self) -> int:
        return self.fft_size // 2 + 1


@dataclass(frozen=True)
class SourceFingerprint:
    """Filesystem identity snapshot used to invalidate stale cache entries."""

    path: str
    size: int
    mtime_ns: int

    @classmethod
    def from_path(cls, path: Path | str) -> SourceFingerprint:
        resolved = Path(path).resolve()
        st = os.stat(resolved)
        return cls(path=str(resolved), size=st.st_size, mtime_ns=st.st_mtime_ns)


@cache
def _rfft_plan(
    fft_size: int,
) -> tuple[
    tuple[float, ...],
    tuple[int, ...],
    tuple[tuple[complex, ...], ...],
    tuple[complex, ...],
    float,
    float,
]:
    """Precompute Hann window, bit-reversal, and twiddle tables for N-point real FFT."""
    _validate_fft_size(fft_size)
    half_n = fft_size // 2
    two_pi_over_n = 2.0 * math.pi / fft_size
    hann = tuple(0.5 * (1.0 - math.cos(two_pi_over_n * i)) for i in range(fft_size))
    hann_sum = sum(hann)
    inv_interior = 2.0 / (hann_sum * _PCM16_FULL_SCALE)
    inv_edge = 1.0 / (hann_sum * _PCM16_FULL_SCALE)

    bits = half_n.bit_length() - 1
    bitrev_list = [0] * half_n
    for i in range(half_n):
        rev = 0
        x = i
        for _ in range(bits):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        bitrev_list[i] = rev
    bitrev = tuple(bitrev_list)

    stages: list[tuple[complex, ...]] = []
    size = 2
    while size <= half_n:
        half = size // 2
        step = -2.0 * math.pi / size
        stages.append(tuple(cmath.exp(1j * (step * j)) for j in range(half)))
        size <<= 1

    unpack_step = -2.0 * math.pi / fft_size
    unpack_twiddles = tuple(cmath.exp(1j * (unpack_step * k)) for k in range(half_n))

    return (
        hann,
        bitrev,
        tuple(stages),
        unpack_twiddles,
        inv_interior,
        inv_edge,
    )


def rfft_magnitudes(samples: Sequence[int | float], fft_size: int) -> list[float]:
    """Compute normalized positive-frequency magnitudes for N real PCM16 samples.

    Uses the standard N/2-point complex FFT packing trick with a cached Hann window
    and coherent gain normalization so a full-scale (32767) pure sine wave peaks
    near 0 dB (magnitude ~1.0).
    """
    hann, bitrev, stages, unpack_twiddles, inv_interior, inv_edge = _rfft_plan(fft_size)
    half_n = fft_size // 2
    n_avail = min(len(samples), fft_size)

    # Pack N real windowed samples into N/2 complex values in bit-reversed order.
    buf: list[complex] = [0j] * half_n
    full_pairs = n_avail // 2
    for m in range(full_pairs):
        i = m << 1
        buf[bitrev[m]] = complex(samples[i] * hann[i], samples[i + 1] * hann[i + 1])
    if n_avail & 1 and full_pairs < half_n:
        i = full_pairs << 1
        buf[bitrev[full_pairs]] = complex(samples[i] * hann[i], 0.0)

    # Iterative radix-2 Cooley-Tukey complex FFT of size N/2.
    size = 2
    for twiddles in stages:
        half = size >> 1
        for start in range(0, half_n, size):
            for j in range(half):
                idx_a = start + j
                idx_b = idx_a + half
                a = buf[idx_a]
                b = buf[idx_b] * twiddles[j]
                buf[idx_a] = a + b
                buf[idx_b] = a - b
        size <<= 1

    # Unpack N/2 + 1 positive-frequency bins [0 .. N/2] from the N/2-point complex DFT.
    mags = [0.0] * (half_n + 1)
    z0 = buf[0]
    mags[0] = abs(z0.real + z0.imag) * inv_edge
    mags[half_n] = abs(z0.real - z0.imag) * inv_edge

    for k in range(1, half_n):
        zk = buf[k]
        zmk = buf[half_n - k].conjugate()
        even = 0.5 * (zk + zmk)
        odd = -0.5j * (zk - zmk)
        mags[k] = abs(even + unpack_twiddles[k] * odd) * inv_interior

    return mags


def _quantize_column_u8(mags: list[float], drange_db: float, out: bytearray) -> None:
    """Quantize linear magnitudes to uint8 dB values over [-drange_db, 0.0]."""
    scale = 255.0 / drange_db
    floor_db = -drange_db
    log10 = math.log10
    for mag in mags:
        db = 20.0 * log10(mag if mag > _MIN_MAG else _MIN_MAG)
        if db <= floor_db:
            out.append(0)
        elif db >= 0.0:
            out.append(255)
        else:
            q = int(round((db + drange_db) * scale))
            out.append(255 if q > 255 else (0 if q < 0 else q))


@dataclass(frozen=True)
class SpectrogramTile:
    """Palette-independent quantized spectrogram tile for a single channel."""

    channel: int
    level: int
    tile_index: int
    start_frame: int
    end_frame: int
    rate_hz: int
    config: StftConfig
    columns: int
    freq_bins: int
    db_u8: bytes

    @property
    def nyquist_hz(self) -> float:
        return self.rate_hz / 2.0

    @property
    def stride_frames(self) -> int:
        return self.config.hop_size * (1 << self.level)

    def bin_to_hz(self, bin_index: int) -> float:
        _validate_int(bin_index, "bin_index")
        if not 0 <= bin_index < self.freq_bins:
            raise ValueError("bin_index out of range.")
        return bin_index * self.rate_hz / self.config.fft_size

    def hz_to_bin(self, hz: float) -> int:
        if (
            isinstance(hz, bool)
            or not isinstance(hz, (int, float))
            or not math.isfinite(hz)
            or not (0.0 <= hz <= self.nyquist_hz)
        ):
            raise ValueError("hz must be finite and within [0.0, nyquist_hz].")
        return int(round(hz * self.config.fft_size / self.rate_hz))

    def col_to_frame(self, col_index: int) -> int:
        _validate_int(col_index, "col_index")
        if not 0 <= col_index < self.columns:
            raise ValueError("col_index out of range.")
        return self.start_frame + col_index * self.stride_frames

    def db_at(self, col_index: int, bin_index: int) -> float:
        _validate_int(col_index, "col_index")
        _validate_int(bin_index, "bin_index")
        if not 0 <= col_index < self.columns:
            raise ValueError("col_index out of range.")
        if not 0 <= bin_index < self.freq_bins:
            raise ValueError("bin_index out of range.")
        u8 = self.db_u8[col_index * self.freq_bins + bin_index]
        return (u8 / 255.0 - 1.0) * self.config.drange_db


@dataclass(frozen=True)
class SpectrogramView:
    """Rendered 2D spectrogram viewport in row-major top-to-bottom uint8 dB layout."""

    channel: int
    span: SampleSpan
    rate_hz: int
    level: int
    width: int
    height: int
    config: StftConfig
    db_u8: bytes
    tiles_hit: int
    tiles_missed: int

    @property
    def nyquist_hz(self) -> float:
        return self.rate_hz / 2.0


def choose_level(span_frames: int, target_width: int, hop_size: int) -> int:
    """Pick the smallest non-negative pyramid level keeping columns <= target_width."""
    _validate_int(span_frames, "span_frames")
    _validate_int(target_width, "target_width")
    _validate_int(hop_size, "hop_size")
    if span_frames < 0:
        raise ValueError("span_frames must be non-negative.")
    if target_width <= 0:
        raise ValueError("target_width must be positive.")
    if hop_size <= 0:
        raise ValueError("hop_size must be positive.")

    limit = max(1, target_width)
    level = 0
    while span_frames / (hop_size * (1 << level)) > limit:
        level += 1
    return level


def analyze_tile(
    path: Path | str,
    channel: int,
    span: SampleSpan,
    config: StftConfig | None = None,
    *,
    level: int = 0,
    tile_index: int = 0,
    tile_columns: int = DEFAULT_TILE_COLUMNS,
    info: AudioInfo | None = None,
) -> SpectrogramTile:
    """Compute a quantized STFT tile for a single channel over a bounded frame span."""
    cfg = StftConfig() if config is None else config
    _validate_int(channel, "channel")
    _validate_int(level, "level")
    _validate_int(tile_index, "tile_index")
    _validate_int(tile_columns, "tile_columns")
    if level < 0:
        raise ValueError("level must be non-negative.")
    if tile_index < 0:
        raise ValueError("tile_index must be non-negative.")
    if tile_columns <= 0:
        raise ValueError("tile_columns must be positive.")

    audio_info = probe(path) if info is None else info
    if not 0 <= channel < audio_info.channels:
        raise ValueError(f"channel {channel} out of range for {audio_info.channels} channel(s).")
    span.validate_for(audio_info.frames)

    stride = cfg.hop_size * (1 << level)
    freq_bins = cfg.freq_bins

    if span.frames == 0:
        return SpectrogramTile(
            channel=channel,
            level=level,
            tile_index=tile_index,
            start_frame=span.start_frame,
            end_frame=span.end_frame,
            rate_hz=audio_info.rate_hz,
            config=cfg,
            columns=0,
            freq_bins=freq_bins,
            db_u8=b"",
        )

    first_g = (span.start_frame + stride - 1) // stride
    end_g = (span.end_frame + stride - 1) // stride
    if first_g >= end_g:
        first_g = span.start_frame // stride
        end_g = first_g + 1

    col_frames = [g * stride for g in range(first_g, end_g)]
    n_cols = len(col_frames)
    out = bytearray()
    fft_size = cfg.fft_size
    channels = audio_info.channels
    drange_db = cfg.drange_db

    if stride <= fft_size:
        read_start = col_frames[0]
        read_end = min(audio_info.frames, col_frames[-1] + fft_size)
        buf = array("h")
        for block in read_blocks(
            path,
            SampleSpan(read_start, read_end),
            block_frames=DEFAULT_BLOCK_FRAMES,
        ):
            if channels == 1:
                buf.frombytes(block.pcm16)
            else:
                interleaved = array("h")
                interleaved.frombytes(block.pcm16)
                buf.extend(interleaved[channel::channels])

        for col_frame in col_frames:
            offset = col_frame - read_start
            window_samples = buf[offset : offset + fft_size]
            mags = rfft_magnitudes(window_samples, fft_size)
            _quantize_column_u8(mags, drange_db, out)
    else:
        with wave.open(str(path), "rb") as wav:
            if (
                wav.getcomptype() != "NONE"
                or wav.getnchannels() != channels
                or wav.getsampwidth() != 2
                or wav.getnframes() < audio_info.frames
            ):
                raise ValueError("WAV header does not match expected AudioInfo.")
            for col_frame in col_frames:
                to_read = min(fft_size, audio_info.frames - col_frame)
                wav.setpos(col_frame)
                raw = wav.readframes(to_read)
                expected_bytes = to_read * channels * 2
                if len(raw) != expected_bytes:
                    raise ValueError("Truncated WAV data.")
                tmp = array("h")
                tmp.frombytes(raw)
                window_samples = tmp if channels == 1 else tmp[channel::channels]
                mags = rfft_magnitudes(window_samples, fft_size)
                _quantize_column_u8(mags, drange_db, out)

    return SpectrogramTile(
        channel=channel,
        level=level,
        tile_index=tile_index,
        start_frame=col_frames[0],
        end_frame=span.end_frame,
        rate_hz=audio_info.rate_hz,
        config=cfg,
        columns=n_cols,
        freq_bins=freq_bins,
        db_u8=bytes(out),
    )


class SpectrogramCache:
    """Memory-bounded LRU cache for palette-independent spectrogram tiles."""

    def __init__(
        self,
        max_bytes: int = 64 * 1024 * 1024,
        tile_columns: int = DEFAULT_TILE_COLUMNS,
    ) -> None:
        _validate_int(max_bytes, "max_bytes")
        _validate_int(tile_columns, "tile_columns")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive.")
        if tile_columns <= 0:
            raise ValueError("tile_columns must be positive.")
        self._max_bytes = max_bytes
        self._tile_columns = tile_columns
        self._entries: OrderedDict[
            tuple[SourceFingerprint, int, int, int, int, StftConfig, int],
            SpectrogramTile,
        ] = OrderedDict()
        self._path_fingerprints: dict[str, SourceFingerprint] = {}
        self._hits = 0
        self._misses = 0
        self._current_bytes = 0

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def tile_columns(self) -> int:
        return self._tile_columns

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def current_bytes(self) -> int:
        return self._current_bytes

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def _evict_resolved_path(self, resolved_path: str) -> int:
        stale_keys = [k for k in self._entries if k[0].path == resolved_path]
        for key in stale_keys:
            tile = self._entries.pop(key)
            self._current_bytes -= len(tile.db_u8)
        return len(stale_keys)

    def _check_fingerprint(self, path: Path | str) -> SourceFingerprint:
        fp = SourceFingerprint.from_path(path)
        prev = self._path_fingerprints.get(fp.path)
        if prev is not None and prev != fp:
            self._evict_resolved_path(fp.path)
        self._path_fingerprints[fp.path] = fp
        return fp

    def invalidate_path(self, path: Path | str) -> int:
        """Evict all cached tiles for a resolved source path."""
        resolved = str(Path(path).resolve())
        removed = self._evict_resolved_path(resolved)
        self._path_fingerprints.pop(resolved, None)
        return removed

    def clear(self) -> None:
        """Remove all cached tiles and tracked file fingerprints."""
        self._entries.clear()
        self._path_fingerprints.clear()
        self._current_bytes = 0

    def get_or_compute_tile(
        self,
        path: Path | str,
        channel: int,
        level: int,
        tile_index: int,
        config: StftConfig | None = None,
        *,
        info: AudioInfo | None = None,
    ) -> tuple[SpectrogramTile, bool]:
        """Return `(tile, was_hit)`, computing and caching on miss with LRU eviction."""
        cfg = StftConfig() if config is None else config
        _validate_int(channel, "channel")
        _validate_int(level, "level")
        _validate_int(tile_index, "tile_index")
        if level < 0:
            raise ValueError("level must be non-negative.")
        if tile_index < 0:
            raise ValueError("tile_index must be non-negative.")

        fp = self._check_fingerprint(path)
        key = (fp, FORMAT_VERSION, channel, level, tile_index, cfg, self._tile_columns)
        cached = self._entries.get(key)
        if cached is not None:
            self._entries.move_to_end(key)
            self._hits += 1
            return (cached, True)

        audio_info = probe(path) if info is None else info
        if not 0 <= channel < audio_info.channels:
            raise ValueError(
                f"channel {channel} out of range for {audio_info.channels} channel(s)."
            )
        stride = cfg.hop_size * (1 << level)
        tile_span_frames = self._tile_columns * stride
        start_frame = tile_index * tile_span_frames
        if start_frame >= audio_info.frames:
            raise ValueError("tile_index exceeds audio length.")
        end_frame = min(audio_info.frames, start_frame + tile_span_frames)

        tile = analyze_tile(
            path,
            channel,
            SampleSpan(start_frame, end_frame),
            cfg,
            level=level,
            tile_index=tile_index,
            tile_columns=self._tile_columns,
            info=audio_info,
        )
        if self._check_fingerprint(path) != fp:
            raise ValueError("Source WAV changed during spectral analysis.")
        self._misses += 1

        tile_bytes = len(tile.db_u8)
        if tile_bytes <= self._max_bytes:
            while self._entries and self._current_bytes + tile_bytes > self._max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self._current_bytes -= len(evicted.db_u8)
            self._entries[key] = tile
            self._current_bytes += tile_bytes

        return (tile, False)

    def render_view(
        self,
        path: Path | str,
        channel: int,
        span: SampleSpan,
        width: int,
        height: int,
        config: StftConfig | None = None,
        *,
        info: AudioInfo | None = None,
    ) -> SpectrogramView:
        """Render a viewport of dimensions `(width, height)` for `span` using cached tiles."""
        cfg = StftConfig() if config is None else config
        _validate_int(channel, "channel")
        _validate_int(width, "width")
        _validate_int(height, "height")
        if width <= 0:
            raise ValueError("width must be positive.")
        if height <= 0:
            raise ValueError("height must be positive.")

        fp = self._check_fingerprint(path)
        audio_info = probe(path) if info is None else info
        if not 0 <= channel < audio_info.channels:
            raise ValueError(
                f"channel {channel} out of range for {audio_info.channels} channel(s)."
            )
        span.validate_for(audio_info.frames)
        if span.frames <= 0:
            raise ValueError("span must be non-empty.")

        level = choose_level(span.frames, width, cfg.hop_size)
        stride = cfg.hop_size * (1 << level)
        tile_span_frames = self._tile_columns * stride

        first_tile = span.start_frame // tile_span_frames
        last_tile = (span.end_frame - 1) // tile_span_frames

        tiles: dict[int, SpectrogramTile] = {}
        tiles_hit = 0
        tiles_missed = 0
        for t_idx in range(first_tile, last_tile + 1):
            tile, was_hit = self.get_or_compute_tile(
                path,
                channel,
                level,
                t_idx,
                cfg,
                info=audio_info,
            )
            tiles[t_idx] = tile
            if was_hit:
                tiles_hit += 1
            else:
                tiles_missed += 1

        freq_bins = cfg.freq_bins
        span_start = span.start_frame
        span_frames = span.frames
        span_last = span.end_frame - 1
        tile_cols = self._tile_columns

        col_sources: list[tuple[bytes, int]] = []
        for x in range(width):
            target_frame = span_start + int((x + 0.5) * span_frames / width)
            if target_frame > span_last:
                target_frame = span_last
            global_col = target_frame // stride
            t_idx = global_col // tile_cols
            if t_idx < first_tile:
                t_idx = first_tile
            elif t_idx > last_tile:
                t_idx = last_tile
            tile = tiles[t_idx]
            local_col = global_col - t_idx * tile_cols
            if local_col < 0:
                local_col = 0
            elif local_col >= tile.columns:
                local_col = tile.columns - 1
            col_sources.append((tile.db_u8, local_col * freq_bins))

        out = bytearray(width * height)
        if height == 1:
            for x, (buf, col_base) in enumerate(col_sources):
                out[x] = max(buf[col_base : col_base + freq_bins])
        elif height < freq_bins:
            # Max-pool across the frequency bins covered by each vertical pixel row
            # so narrowband tones never vanish between rows.
            bin_ranges: list[tuple[int, int]] = []
            for y in range(height):
                b_lo = int((height - 1 - y) * freq_bins / height)
                b_hi = int(math.ceil((height - y) * freq_bins / height)) - 1
                if b_lo < 0:
                    b_lo = 0
                if b_hi < b_lo:
                    b_hi = b_lo
                if b_hi >= freq_bins:
                    b_hi = freq_bins - 1
                bin_ranges.append((b_lo, b_hi + 1))

            for y, (b_start, b_stop) in enumerate(bin_ranges):
                row_offset = y * width
                for x, (buf, col_base) in enumerate(col_sources):
                    out[row_offset + x] = max(buf[col_base + b_start : col_base + b_stop])
        else:
            max_bin = freq_bins - 1
            denom = height - 1
            bin_indices = [
                int(round((denom - y) * max_bin / denom)) for y in range(height)
            ]
            for y, b_idx in enumerate(bin_indices):
                row_offset = y * width
                for x, (buf, col_base) in enumerate(col_sources):
                    out[row_offset + x] = buf[col_base + b_idx]

        if self._check_fingerprint(path) != fp:
            raise ValueError("Source WAV changed during spectral analysis.")
        return SpectrogramView(
            channel=channel,
            span=span,
            rate_hz=audio_info.rate_hz,
            level=level,
            width=width,
            height=height,
            config=cfg,
            db_u8=bytes(out),
            tiles_hit=tiles_hit,
            tiles_missed=tiles_missed,
        )


def _interpolate_palette(
    stops: Sequence[tuple[int, int, int]],
) -> tuple[tuple[int, int, int], ...]:
    n_seg = len(stops) - 1
    table: list[tuple[int, int, int]] = []
    for i in range(256):
        pos = i * n_seg / 255.0
        idx = int(pos)
        if idx >= n_seg:
            table.append(stops[-1])
        else:
            t = pos - idx
            r0, g0, b0 = stops[idx]
            r1, g1, b1 = stops[idx + 1]
            table.append(
                (
                    int(round(r0 + (r1 - r0) * t)),
                    int(round(g0 + (g1 - g0) * t)),
                    int(round(b0 + (b1 - b0) * t)),
                )
            )
    return tuple(table)


_INFERNO_STOPS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 4),
    (22, 11, 57),
    (66, 10, 104),
    (106, 23, 110),
    (147, 38, 103),
    (188, 55, 84),
    (221, 81, 58),
    (243, 120, 25),
    (252, 165, 10),
    (246, 215, 70),
    (252, 255, 164),
)

_VIRIDIS_STOPS: tuple[tuple[int, int, int], ...] = (
    (68, 1, 84),
    (72, 35, 116),
    (64, 67, 135),
    (52, 94, 141),
    (41, 120, 142),
    (32, 144, 140),
    (34, 167, 132),
    (68, 190, 112),
    (121, 209, 81),
    (189, 222, 38),
    (253, 231, 37),
)

PALETTES: dict[str, tuple[tuple[int, int, int], ...]] = {
    "inferno": _interpolate_palette(_INFERNO_STOPS),
    "viridis": _interpolate_palette(_VIRIDIS_STOPS),
    "grayscale": tuple((i, i, i) for i in range(256)),
}

_PALETTE_BYTES: dict[str, tuple[bytes, ...]] = {
    name: tuple(bytes(rgb) for rgb in table) for name, table in PALETTES.items()
}


def render_ppm(view: SpectrogramView, palette: str = "inferno") -> bytes:
    """Render a SpectrogramView to binary PPM (P6) bytes using a named palette."""
    lut = _PALETTE_BYTES.get(palette)
    if lut is None:
        raise ValueError(f"Unknown palette: {palette!r}.")
    header = f"P6\n{view.width} {view.height}\n255\n".encode("ascii")
    return header + b"".join(map(lut.__getitem__, view.db_u8))
