"""Pure-Python min/max waveform engine, LRU peak tile cache, and PPM renderer."""
from __future__ import annotations

from array import array
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import math
from pathlib import Path
import sys

from oar.audio_io import DEFAULT_BLOCK_FRAMES, probe, read_blocks
from oar.spectral import SourceFingerprint
from oar.timeline import AudioInfo, SampleSpan

FORMAT_VERSION = 1
DEFAULT_PEAK_BLOCK_FRAMES = 256
DEFAULT_TILE_BUCKETS = 256
_PCM16_MIN = -32768
_PCM16_MAX = 32767
_PCM16_FULL_SCALE = 32768.0
_SENTINEL_MIN = _PCM16_MAX + 1
_SENTINEL_MAX = _PCM16_MIN - 1


class WaveformCancelled(Exception):
    """Raised when a waveform computation is cooperatively cancelled."""


def _validate_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")


def _validate_positive_int(value: int, name: str) -> None:
    _validate_int(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _validate_non_negative_int(value: int, name: str) -> None:
    _validate_int(value, name)
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")


def _validate_rgb(rgb: tuple[int, int, int], name: str) -> tuple[int, int, int]:
    if not isinstance(rgb, tuple) or len(rgb) != 3:
        raise ValueError(f"{name} must be a 3-tuple of integers in [0, 255].")
    for component in rgb:
        if isinstance(component, bool) or not isinstance(component, int) or not 0 <= component <= 255:
            raise ValueError(f"{name} must be a 3-tuple of integers in [0, 255].")
    return rgb


def _check_cancelled(is_cancelled: Callable[[], bool] | None) -> None:
    if is_cancelled is not None and is_cancelled():
        raise WaveformCancelled("Waveform operation cancelled.")


def _extract_channel_pcm16(pcm16: bytes, channel: int, channels: int) -> array:
    samples = array("h")
    samples.frombytes(pcm16)
    if sys.byteorder != "little":
        samples.byteswap()
    if channels == 1:
        return samples
    return samples[channel::channels]


@dataclass(frozen=True, slots=True)
class WaveformTile:
    """Fixed-grid min/max peak tile for a single channel at a given bucket resolution."""

    channel: int
    bucket_frames: int
    tile_index: int
    start_frame: int
    end_frame: int
    rate_hz: int
    buckets: int
    mins: tuple[int, ...]
    maxs: tuple[int, ...]

    @property
    def nbytes(self) -> int:
        """Conservative size of the Python objects retained by this peak tile."""
        return (sys.getsizeof(self)
                + sum(sys.getsizeof(value) for value in (
                    self.channel, self.bucket_frames, self.tile_index,
                    self.start_frame, self.end_frame, self.rate_hz, self.buckets))
                + sys.getsizeof(self.mins) + sys.getsizeof(self.maxs)
                + sum(sys.getsizeof(value) for value in self.mins)
                + sum(sys.getsizeof(value) for value in self.maxs))


@dataclass(frozen=True)
class WaveformView:
    """Min/max waveform columns for a channel over a frame span."""

    channel: int
    span: SampleSpan
    rate_hz: int
    width: int
    mins: tuple[int, ...]
    maxs: tuple[int, ...]
    tiles_hit: int
    tiles_missed: int


def choose_bucket_frames(span_frames: int, width: int) -> int:
    """Choose a power-of-2 bucket size (frames per min/max pair) for a viewport."""
    _validate_positive_int(span_frames, "span_frames")
    _validate_positive_int(width, "width")
    raw = span_frames // (width * 4)
    if raw <= 1:
        return 1
    return 1 << (raw.bit_length() - 1)


def _fill_high_magnification_gaps(
    col_min: list[int],
    col_max: list[int],
) -> None:
    """Carry nearest sample across empty columns when span.frames < width."""
    width = len(col_min)
    last_min = 0
    last_max = 0
    found = False
    for x in range(width):
        if col_min[x] <= col_max[x]:
            last_min = col_min[x]
            last_max = col_max[x]
            found = True
        elif found:
            col_min[x] = last_min
            col_max[x] = last_max
    if not found:
        for x in range(width):
            col_min[x] = 0
            col_max[x] = 0


def compute_minmax_columns(
    path: Path | str,
    channel: int,
    span: SampleSpan,
    width: int,
    *,
    info: AudioInfo | None = None,
    block_frames: int = DEFAULT_BLOCK_FRAMES,
    is_cancelled: Callable[[], bool] | None = None,
) -> WaveformView:
    """Compute exact min/max waveform columns directly from bounded WAV reads."""
    _validate_int(channel, "channel")
    _validate_positive_int(width, "width")
    _validate_positive_int(block_frames, "block_frames")
    _check_cancelled(is_cancelled)

    audio_info = probe(path) if info is None else info
    if not 0 <= channel < audio_info.channels:
        raise ValueError(
            f"channel {channel} out of range for {audio_info.channels} channel(s)."
        )
    span.validate_for(audio_info.frames)
    if span.frames <= 0:
        raise ValueError("span must be non-empty.")

    span_start = span.start_frame
    span_frames = span.frames
    channels = audio_info.channels

    col_min = [_SENTINEL_MIN] * width
    col_max = [_SENTINEL_MAX] * width

    for block in read_blocks(path, span=span, block_frames=block_frames):
        _check_cancelled(is_cancelled)
        chan_samples = _extract_channel_pcm16(block.pcm16, channel, channels)
        block_rel_start = block.start_frame - span_start
        block_rel_end = block_rel_start + block.frames

        x_first = (block_rel_start * width) // span_frames
        x_last = ((block_rel_end - 1) * width) // span_frames
        if x_last >= width:
            x_last = width - 1

        for x in range(x_first, x_last + 1):
            r0 = (x * span_frames + width - 1) // width
            r1 = ((x + 1) * span_frames + width - 1) // width
            if r0 < block_rel_start:
                r0 = block_rel_start
            if r1 > block_rel_end:
                r1 = block_rel_end
            if r0 < r1:
                seg = chan_samples[r0 - block_rel_start : r1 - block_rel_start]
                s_min = min(seg)
                s_max = max(seg)
                if s_min < col_min[x]:
                    col_min[x] = s_min
                if s_max > col_max[x]:
                    col_max[x] = s_max

    if span_frames < width:
        _fill_high_magnification_gaps(col_min, col_max)

    return WaveformView(
        channel=channel,
        span=span,
        rate_hz=audio_info.rate_hz,
        width=width,
        mins=tuple(col_min),
        maxs=tuple(col_max),
        tiles_hit=0,
        tiles_missed=0,
    )


def _compute_peak_tile(
    path: Path | str,
    channel: int,
    bucket_frames: int,
    tile_index: int,
    start_frame: int,
    end_frame: int,
    audio_info: AudioInfo,
    *,
    block_frames: int = DEFAULT_BLOCK_FRAMES,
    is_cancelled: Callable[[], bool] | None = None,
) -> WaveformTile:
    """Stream bounded WAV blocks to build a fixed-grid min/max peak tile."""
    _check_cancelled(is_cancelled)
    tile_frames = end_frame - start_frame
    n_buckets = (tile_frames + bucket_frames - 1) // bucket_frames
    channels = audio_info.channels

    if bucket_frames == 1:
        raw_vals = array("h")
        for block in read_blocks(
            path,
            span=SampleSpan(start_frame, end_frame),
            block_frames=block_frames,
        ):
            _check_cancelled(is_cancelled)
            raw_vals.extend(_extract_channel_pcm16(block.pcm16, channel, channels))
        vals_tuple = tuple(raw_vals)
        return WaveformTile(
            channel=channel,
            bucket_frames=1,
            tile_index=tile_index,
            start_frame=start_frame,
            end_frame=end_frame,
            rate_hz=audio_info.rate_hz,
            buckets=len(vals_tuple),
            mins=vals_tuple,
            maxs=vals_tuple,
        )

    b_mins = [_SENTINEL_MIN] * n_buckets
    b_maxs = [_SENTINEL_MAX] * n_buckets

    for block in read_blocks(
        path,
        span=SampleSpan(start_frame, end_frame),
        block_frames=block_frames,
    ):
        _check_cancelled(is_cancelled)
        chan_samples = _extract_channel_pcm16(block.pcm16, channel, channels)
        block_rel_start = block.start_frame - start_frame
        block_rel_end = block_rel_start + block.frames

        b_first = block_rel_start // bucket_frames
        b_last = (block_rel_end - 1) // bucket_frames
        for b in range(b_first, b_last + 1):
            r0 = b * bucket_frames
            r1 = r0 + bucket_frames
            if r0 < block_rel_start:
                r0 = block_rel_start
            if r1 > block_rel_end:
                r1 = block_rel_end
            if r0 < r1:
                seg = chan_samples[r0 - block_rel_start : r1 - block_rel_start]
                s_min = min(seg)
                s_max = max(seg)
                if s_min < b_mins[b]:
                    b_mins[b] = s_min
                if s_max > b_maxs[b]:
                    b_maxs[b] = s_max

    return WaveformTile(
        channel=channel,
        bucket_frames=bucket_frames,
        tile_index=tile_index,
        start_frame=start_frame,
        end_frame=end_frame,
        rate_hz=audio_info.rate_hz,
        buckets=n_buckets,
        mins=tuple(b_mins),
        maxs=tuple(b_maxs),
    )


class WaveformCache:
    """Memory-bounded LRU cache for fixed-grid min/max waveform peak tiles.

    Instances are not thread-safe. Callers sharing an instance across threads
    must serialize every operation, including invalidation and clearing.
    Exact edge caching retains source PCM in memory until eviction or clear;
    current_bytes accounts for cache entries, not temporary working memory.
    """

    def __init__(
        self,
        max_bytes: int = 32 * 1024 * 1024,
        tile_buckets: int = DEFAULT_TILE_BUCKETS,
        *,
        block_frames: int = DEFAULT_BLOCK_FRAMES,
    ) -> None:
        _validate_positive_int(max_bytes, "max_bytes")
        _validate_positive_int(tile_buckets, "tile_buckets")
        _validate_positive_int(block_frames, "block_frames")
        self._max_bytes = max_bytes
        self._tile_buckets = tile_buckets
        self._block_frames = block_frames
        self._entries: OrderedDict[
            tuple[SourceFingerprint, int, int, int, int, int],
            WaveformTile,
        ] = OrderedDict()
        self._path_fingerprints: dict[str, SourceFingerprint] = {}
        self._hits = 0
        self._misses = 0
        self._current_bytes = 0
        # ponytail: fixed edge reservations cap tile capacity at 3/8;
        # switch to a shared LRU if measured workloads need dynamic allocation.
        self._edge_limit = max_bytes // 8
        self._edge_bytes = 0
        # Raw boundary buckets are bounded separately to reuse exact samples on pan.
        self._raw_limit = max_bytes // 2
        self._raw_bytes = 0
        self._raw_edges: OrderedDict[tuple, tuple[array, array, array]] = OrderedDict()
        self._edges: OrderedDict[
            tuple[SourceFingerprint, int, int, int], tuple[int, int, int]
        ] = OrderedDict()

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def tile_buckets(self) -> int:
        return self._tile_buckets

    @property
    def block_frames(self) -> int:
        return self._block_frames

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def current_bytes(self) -> int:
        return self._current_bytes + self._edge_bytes + self._raw_bytes

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def _evict_resolved_path(self, resolved_path: str) -> int:
        stale_keys = [k for k in self._entries if k[0].path == resolved_path]
        for key in stale_keys:
            tile = self._entries.pop(key)
            self._current_bytes -= tile.nbytes
        stale_edges = [key for key in self._edges if key[0].path == resolved_path]
        for key in stale_edges:
            self._edge_bytes -= self._edges.pop(key)[2]
        stale_raw = [key for key in self._raw_edges if key[0].path == resolved_path]
        for key in stale_raw:
            self._raw_bytes -= self._raw_entry_size(key, self._raw_edges.pop(key))
        return len(stale_keys) + len(stale_edges) + len(stale_raw)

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
        self._edges.clear()
        self._edge_bytes = 0
        self._raw_edges.clear()
        self._raw_bytes = 0

    def _raw_entry_size(self, key, samples):
        return (sys.getsizeof(key) + sum(sys.getsizeof(item) for item in key)
                + sys.getsizeof(key[0].path) + sys.getsizeof(key[0].__dict__)
                + sys.getsizeof(samples) + sum(sys.getsizeof(part) for part in samples) + 128)

    def _store_raw(self, key, samples):
        size = self._raw_entry_size(key, samples)
        if size > self._raw_limit:
            return
        if key in self._raw_edges:
            self._raw_bytes -= self._raw_entry_size(key, self._raw_edges.pop(key))
        while self._raw_edges and self._raw_bytes + size > self._raw_limit:
            old_key, old_samples = self._raw_edges.popitem(last=False)
            self._raw_bytes -= self._raw_entry_size(old_key, old_samples)
        self._raw_edges[key] = samples
        self._raw_bytes += size

    def _store_edge(self, key, low: int, high: int) -> None:
        # Count shared objects again and allow for OrderedDict entry overhead.
        size = (sys.getsizeof(key) + sum(sys.getsizeof(item) for item in key)
                + sys.getsizeof(key[0].path) + sys.getsizeof(key[0].__dict__)
                + sys.getsizeof((low, high, 0))
                + sys.getsizeof(low) + sys.getsizeof(high) + sys.getsizeof(0) + 128)
        if size > self._edge_limit:
            return
        if key in self._edges:
            self._edge_bytes -= self._edges.pop(key)[2]
        while self._edges and self._edge_bytes + size > self._edge_limit:
            self._edge_bytes -= self._edges.popitem(last=False)[1][2]
        self._edges[key] = (low, high, size)
        self._edge_bytes += size

    def get_or_compute_tile(
        self,
        path: Path | str,
        channel: int,
        bucket_frames: int,
        tile_index: int,
        *,
        info: AudioInfo | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> tuple[WaveformTile, bool]:
        """Return `(tile, was_hit)`, computing and caching on miss with LRU eviction."""
        _validate_int(channel, "channel")
        _validate_positive_int(bucket_frames, "bucket_frames")
        _validate_non_negative_int(tile_index, "tile_index")
        _check_cancelled(is_cancelled)

        fp = self._check_fingerprint(path)
        key = (fp, FORMAT_VERSION, channel, bucket_frames, tile_index, self._tile_buckets)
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
        tile_span_frames = self._tile_buckets * bucket_frames
        start_frame = tile_index * tile_span_frames
        if start_frame >= audio_info.frames:
            raise ValueError("tile_index exceeds audio length.")
        end_frame = min(audio_info.frames, start_frame + tile_span_frames)

        tile = _compute_peak_tile(
            path,
            channel,
            bucket_frames,
            tile_index,
            start_frame,
            end_frame,
            audio_info,
            block_frames=self._block_frames,
            is_cancelled=is_cancelled,
        )
        _check_cancelled(is_cancelled)
        if SourceFingerprint.from_path(path) != fp:
            self.invalidate_path(path)
            raise ValueError("Source WAV changed during waveform computation.")
        self._misses += 1

        tile_bytes = tile.nbytes
        tile_limit = self._max_bytes - self._edge_limit - self._raw_limit
        if tile_bytes <= tile_limit:
            while self._entries and self._current_bytes + tile_bytes > tile_limit:
                _, evicted = self._entries.popitem(last=False)
                self._current_bytes -= evicted.nbytes
            self._entries[key] = tile
            self._current_bytes += tile_bytes

        return (tile, False)

    def render_view(
        self,
        path: Path | str,
        channel: int,
        span: SampleSpan,
        width: int,
        *,
        info: AudioInfo | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> WaveformView:
        """Render min/max waveform columns for `span` using fixed-grid cached peak tiles."""
        _validate_int(channel, "channel")
        _validate_positive_int(width, "width")
        _check_cancelled(is_cancelled)

        audio_info = probe(path) if info is None else info
        if not 0 <= channel < audio_info.channels:
            raise ValueError(
                f"channel {channel} out of range for {audio_info.channels} channel(s)."
            )
        span.validate_for(audio_info.frames)
        if span.frames <= 0:
            raise ValueError("span must be non-empty.")

        fingerprint = self._check_fingerprint(path)
        bucket_frames = choose_bucket_frames(span.frames, width)
        tile_buckets = self._tile_buckets
        tile_span_frames = tile_buckets * bucket_frames

        first_tile = span.start_frame // tile_span_frames
        last_tile = (span.end_frame - 1) // tile_span_frames

        tiles: dict[int, WaveformTile] = {}
        tiles_hit = 0
        tiles_missed = 0
        for t_idx in range(first_tile, last_tile + 1):
            _check_cancelled(is_cancelled)
            tile, was_hit = self.get_or_compute_tile(
                path,
                channel,
                bucket_frames,
                t_idx,
                info=audio_info,
                is_cancelled=is_cancelled,
            )
            tiles[t_idx] = tile
            if was_hit:
                tiles_hit += 1
            else:
                tiles_missed += 1

        span_start = span.start_frame
        span_frames = span.frames

        col_min = [_SENTINEL_MIN] * width
        col_max = [_SENTINEL_MAX] * width
        edge_fragments: dict[int, list[tuple[int, int, int]]] = {}

        for x in range(width):
            r0 = (x * span_frames + width - 1) // width
            r1 = ((x + 1) * span_frames + width - 1) // width
            if r0 >= r1:
                continue

            f0 = span_start + r0
            f1 = span_start + r1 - 1
            b_start = f0 // bucket_frames
            b_end = f1 // bucket_frames
            # A coarse bucket may straddle two columns or the viewport edge.
            # Reuse only whole buckets; group partial fragments by source bucket
            # so neighboring columns share a bounded read of their boundary.
            if f0 % bucket_frames:
                edge_fragments.setdefault(b_start, []).append(
                    (f0, min(f1 + 1, (b_start + 1) * bucket_frames), x))
                b_start += 1
            if (f1 + 1) % bucket_frames and b_end >= b_start:
                edge_fragments.setdefault(b_end, []).append(
                    (b_end * bucket_frames, f1 + 1, x))
                b_end -= 1

            c_min = _SENTINEL_MIN
            c_max = _SENTINEL_MAX

            cur_b = b_start
            while cur_b <= b_end:
                t_idx = cur_b // tile_buckets
                tile = tiles[t_idx]
                local_start = cur_b - t_idx * tile_buckets
                tile_end_global = (t_idx + 1) * tile_buckets - 1
                chunk_end_global = b_end if b_end < tile_end_global else tile_end_global
                local_end = chunk_end_global - t_idx * tile_buckets
                if local_end >= tile.buckets:
                    local_end = tile.buckets - 1

                if local_start == local_end:
                    v_min = tile.mins[local_start]
                    v_max = tile.maxs[local_start]
                else:
                    v_min = min(tile.mins[local_start : local_end + 1])
                    v_max = max(tile.maxs[local_start : local_end + 1])

                if v_min < c_min:
                    c_min = v_min
                if v_max > c_max:
                    c_max = v_max

                cur_b = chunk_end_global + 1

            col_min[x] = c_min
            col_max[x] = c_max

        pending_edges = []
        pending_raw = []
        pending_raw_bytes = 0
        for bucket, fragments in edge_fragments.items():
            _check_cancelled(is_cancelled)
            missing = []
            for lo, hi, x in fragments:
                key = (fingerprint, channel, lo, hi)
                cached = self._edges.get(key)
                if cached is None:
                    missing.append((lo, hi, x, key))
                else:
                    self._edges.move_to_end(key)
                    col_min[x] = min(col_min[x], cached[0])
                    col_max[x] = max(col_max[x], cached[1])
            if not missing:
                continue
            raw_key = (fingerprint, channel, bucket_frames, bucket)
            cached_bucket = self._raw_edges.get(raw_key)
            bucket_start = bucket * bucket_frames
            bucket_end = min(audio_info.frames, bucket_start + bucket_frames)
            raw_estimate = (bucket_end - bucket_start) * 2 + (bucket_end - bucket_start) // 16 + 1536
            if cached_bucket is None and pending_raw_bytes + raw_estimate > self._raw_limit:
                edge_span = SampleSpan(min(lo for lo, _, _, _ in missing),
                                       max(hi for _, hi, _, _ in missing))
                edge_min = [_SENTINEL_MIN] * len(missing)
                edge_max = [_SENTINEL_MAX] * len(missing)
                for block in read_blocks(path, span=edge_span, block_frames=self._block_frames):
                    _check_cancelled(is_cancelled)
                    block_samples = _extract_channel_pcm16(block.pcm16, channel, audio_info.channels)
                    for i, (lo, hi, _, _) in enumerate(missing):
                        start = max(lo, block.start_frame) - block.start_frame
                        end = min(hi, block.start_frame + block.frames) - block.start_frame
                        if start < end:
                            values = block_samples[start:end]
                            edge_min[i] = min(edge_min[i], min(values))
                            edge_max[i] = max(edge_max[i], max(values))
                for i, (_, _, x, key) in enumerate(missing):
                    col_min[x] = min(col_min[x], edge_min[i])
                    col_max[x] = max(col_max[x], edge_max[i])
                    pending_edges.append((key, edge_min[i], edge_max[i]))
                continue
            if cached_bucket is None:
                samples = array('h')
                edge_span = SampleSpan(bucket_start, bucket_end)
                for block in read_blocks(path, span=edge_span, block_frames=self._block_frames):
                    _check_cancelled(is_cancelled)
                    samples.extend(_extract_channel_pcm16(block.pcm16, channel, audio_info.channels))
                mins = array('h')
                maxs = array('h')
                for offset in range(0, len(samples), 64):
                    segment = samples[offset:offset + 64]
                    mins.append(min(segment))
                    maxs.append(max(segment))
                cached_bucket = (samples, mins, maxs)
                pending_raw.append((raw_key, cached_bucket))
                pending_raw_bytes += self._raw_entry_size(raw_key, cached_bucket)
            else:
                self._raw_edges.move_to_end(raw_key)
            samples, mins, maxs = cached_bucket
            for lo, hi, x, key in missing:
                first, last = lo - bucket_start, hi - bucket_start
                left = min(last, ((first + 63) // 64) * 64)
                right = max(left, (last // 64) * 64)
                low, high = _SENTINEL_MIN, _SENTINEL_MAX
                for values in (samples[first:left], mins[left // 64:right // 64],
                               samples[right:last]):
                    if values:
                        low, high = min(low, min(values)), max(high, max(values))
                if right > left:
                    high = max(high, max(maxs[left // 64:right // 64]))
                col_min[x] = min(col_min[x], low)
                col_max[x] = max(col_max[x], high)
                pending_edges.append((key, low, high))

        if span_frames < width:
            _fill_high_magnification_gaps(col_min, col_max)

        _check_cancelled(is_cancelled)
        if SourceFingerprint.from_path(path) != fingerprint:
            self.invalidate_path(path)
            raise ValueError("Source WAV changed during waveform computation.")
        for key, low, high in pending_edges:
            self._store_edge(key, low, high)
        for key, samples in pending_raw:
            self._store_raw(key, samples)
        return WaveformView(
            channel=channel,
            span=span,
            rate_hz=audio_info.rate_hz,
            width=width,
            mins=tuple(col_min),
            maxs=tuple(col_max),
            tiles_hit=tiles_hit,
            tiles_missed=tiles_missed,
        )


def render_waveform_ppm(
    view: WaveformView,
    height: int,
    *,
    vertical_gain: float = 1.0,
    bg_rgb: tuple[int, int, int] = (16, 24, 32),
    wave_rgb: tuple[int, int, int] = (140, 225, 207),
    axis_rgb: tuple[int, int, int] = (42, 62, 74),
) -> bytes:
    """Render a WaveformView to binary PPM (P6) bytes with display-only vertical zoom."""
    _validate_positive_int(height, "height")
    if (
        isinstance(vertical_gain, bool)
        or not isinstance(vertical_gain, (int, float))
        or not math.isfinite(vertical_gain)
        or vertical_gain <= 0.0
    ):
        raise ValueError("vertical_gain must be a positive finite number.")

    bg_r, bg_g, bg_b = _validate_rgb(bg_rgb, "bg_rgb")
    w_r, w_g, w_b = _validate_rgb(wave_rgb, "wave_rgb")
    a_r, a_g, a_b = _validate_rgb(axis_rgb, "axis_rgb")

    width = view.width
    if width <= 0 or len(view.mins) != width or len(view.maxs) != width:
        raise ValueError("WaveformView has invalid width or min/max arrays.")

    row_stride = width * 3
    buf = bytearray(bytes((bg_r, bg_g, bg_b)) * (width * height))

    half_h = (height - 1) / 2.0
    center_y = int(round(half_h))
    axis_row = bytes((a_r, a_g, a_b)) * width
    axis_offset = center_y * row_stride
    buf[axis_offset : axis_offset + row_stride] = axis_row

    scale = vertical_gain / _PCM16_FULL_SCALE
    max_y = height - 1
    mins = view.mins
    maxs = view.maxs

    for x in range(width):
        hi_norm = maxs[x] * scale
        if hi_norm > 1.0:
            hi_norm = 1.0
        elif hi_norm < -1.0:
            hi_norm = -1.0

        lo_norm = mins[x] * scale
        if lo_norm > 1.0:
            lo_norm = 1.0
        elif lo_norm < -1.0:
            lo_norm = -1.0

        y_top = int(round(half_h * (1.0 - hi_norm)))
        y_bottom = int(round(half_h * (1.0 - lo_norm)))
        if y_top < 0:
            y_top = 0
        elif y_top > max_y:
            y_top = max_y
        if y_bottom < y_top:
            y_bottom = y_top
        elif y_bottom > max_y:
            y_bottom = max_y

        x_off = x * 3
        for y in range(y_top, y_bottom + 1):
            idx = y * row_stride + x_off
            buf[idx] = w_r
            buf[idx + 1] = w_g
            buf[idx + 2] = w_b

    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + bytes(buf)
