"""Vectorized (numpy) STFT kernels for profile learning, rendering and spectrogram tiles.

These kernels reproduce the original pure-Python algorithms: the same periodic
Hann window, the same spectral-subtraction gain rule with 3-tap frequency
smoothing and recursive release, the same raised-cosine time/frequency weights
and the same overlap-add normalization. Results differ from the legacy code
only by floating-point rounding (far below one 16-bit LSB before quantization).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cache
import math

import numpy as np

# Frames processed per vectorized batch: bounds working memory to roughly
# BATCH_FRAMES * fft_size * 16 bytes per channel (8 MiB at fft_size=2048).
BATCH_FRAMES = 256


@cache
def hann(size: int) -> np.ndarray:
    """Periodic Hann window, identical to profile.hann_window()."""
    window = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(size, dtype=np.float64) / size)
    window.setflags(write=False)
    return window


def smooth_box_weights(x: np.ndarray, lo: float, hi: float, fade: float) -> np.ndarray:
    """Vectorized raised-cosine box: 1 inside [lo, hi], cosine taper over `fade` outside."""
    x = np.asarray(x, dtype=np.float64)
    dist = np.where(x < lo, lo - x, np.where(x > hi, x - hi, 0.0))
    if fade <= 0.0:
        return np.where(dist == 0.0, 1.0, 0.0)
    taper = 0.5 + 0.5 * np.cos(math.pi * dist / fade)
    return np.where(dist == 0.0, 1.0, np.where(dist >= fade, 0.0, taper))


def half_spectrum(full: Sequence[float], size: int) -> np.ndarray:
    """Positive-frequency bins [0 .. N/2] of a full-length (N) symmetric spectrum."""
    values = np.asarray(full, dtype=np.float64)
    if values.shape[0] == size // 2 + 1:
        return values.copy()
    if values.shape[0] != size:
        raise ValueError(f"Spectrum bin count ({values.shape[0]}) does not match fft_size ({size}).")
    return values[: size // 2 + 1].copy()


def full_spectrum(half: np.ndarray, size: int) -> np.ndarray:
    """Mirror positive-frequency bins [0 .. N/2] into the full N-bin layout."""
    mirrored = half[1 : size // 2][::-1]
    return np.concatenate([half, mirrored])


@dataclass
class DenoiseStage:
    noise_power: np.ndarray  # half spectrum, length N/2 + 1
    minimum_gain: float
    previous: np.ndarray | None = None

    def gains(self, power: np.ndarray) -> np.ndarray:
        ratio = self.noise_power / np.maximum(1e-12, power)
        raw = np.maximum(self.minimum_gain, np.sqrt(np.maximum(0.0, 1.0 - 2.1 * ratio)))
        # 3-tap circular smoothing on the full spectrum, expressed on the half
        # spectrum: the neighbours of DC and Nyquist are their mirror images.
        left = np.concatenate([raw[:, 1:2], raw[:, :-1]], axis=1)
        right = np.concatenate([raw[:, 1:], raw[:, -2:-1]], axis=1)
        smoothed = 0.025 * left + 0.95 * raw + 0.025 * right
        # Open instantly on increases, release with a one-pole filter otherwise.
        prev = self.previous
        for row in range(smoothed.shape[0]):
            current = smoothed[row]
            if prev is not None:
                current = np.where(current >= prev, current, 0.88 * current + 0.12 * prev)
                smoothed[row] = current
            prev = current
        self.previous = None if prev is None else prev.copy()
        return smoothed


@dataclass
class BandGainStage:
    freq_weights: np.ndarray  # half spectrum, length N/2 + 1
    gain_db: float
    start_frame: float
    end_frame: float
    fade_frames: float

    def gains(self, centers: np.ndarray) -> np.ndarray:
        time_weights = smooth_box_weights(centers, self.start_frame, self.end_frame, self.fade_frames)
        exponent = (self.gain_db * time_weights / 20.0)[:, None] * self.freq_weights[None, :]
        return np.power(10.0, exponent)


@dataclass
class ChannelChain:
    """Ordered spectral stages applied to one channel, with recursive state."""

    stages: list[DenoiseStage | BandGainStage] = field(default_factory=list)

    def process(self, frames: np.ndarray, offsets: np.ndarray, size: int) -> np.ndarray:
        """Return windowed, inverse-transformed frames ready for overlap-add."""
        window = hann(size)
        spectrum = np.fft.rfft(frames * window, axis=1)
        if self.stages:
            gains = np.ones(spectrum.shape, dtype=np.float64)
            power = None
            centers = offsets.astype(np.float64) + size / 2.0
            for stage in self.stages:
                if isinstance(stage, DenoiseStage):
                    if power is None:
                        power = spectrum.real ** 2 + spectrum.imag ** 2
                    gains *= stage.gains(power)
                else:
                    gains *= stage.gains(centers)
            spectrum = spectrum * gains
        return np.fft.irfft(spectrum, n=size, axis=1) * window


def frame_offsets(ctx_start: int, ctx_end: int, size: int, hop: int) -> range:
    first = ((ctx_start + hop - size) // hop) * hop
    return range(first, ctx_end, hop)


def stream_stft(
    blocks: Iterable[np.ndarray],
    chains: Sequence[ChannelChain],
    channel_index: Sequence[int],
    ctx_start: int,
    ctx_end: int,
    size: int,
    hop: int,
    *,
    check: Callable[[], None] = lambda: None,
    progress: Callable[[int, int], None] | None = None,
    batch_frames: int = BATCH_FRAMES,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Run the STFT chain over [ctx_start, ctx_end) with bounded memory.

    `blocks` yields float64 arrays shaped (frames, source_channels) covering the
    context span in order. Yields (start_frame, treated, original) chunks shaped
    (frames, len(channel_index)) that tile [ctx_start, ctx_end) in order.
    """
    offsets = frame_offsets(ctx_start, ctx_end, size, hop)
    total = len(offsets)
    n_out = len(channel_index)
    block_iter = iter(blocks)
    first = offsets[0] if total else ctx_start
    # Source samples for positions [buf_start, buf_start + len(buf)); zeros outside the context.
    buf_start = first
    buf = np.zeros((max(0, ctx_start - first), n_out), dtype=np.float64)
    loaded = ctx_start
    # Overlap-add accumulators for positions [acc_start, acc_start + len(acc)).
    acc_start = first
    acc = np.zeros((0, n_out), dtype=np.float64)
    nrm = np.zeros(0, dtype=np.float64)
    window_sq = hann(size) ** 2
    emitted = ctx_start
    done = 0

    for batch_begin in range(0, total, batch_frames):
        check()
        offs = np.asarray(offsets[batch_begin : batch_begin + batch_frames], dtype=np.int64)
        need = int(offs[-1]) + size
        while loaded < min(need, ctx_end):
            block = next(block_iter)
            buf = np.concatenate([buf, block[:, channel_index]])
            loaded += block.shape[0]
        if loaded > ctx_end:
            raise ValueError("Source returned more frames than requested.")
        have = buf_start + buf.shape[0]
        if have < need:
            buf = np.concatenate([buf, np.zeros((need - have, n_out))])

        span_end = need
        if acc_start + acc.shape[0] < span_end:
            grow = span_end - (acc_start + acc.shape[0])
            acc = np.concatenate([acc, np.zeros((grow, n_out))])
            nrm = np.concatenate([nrm, np.zeros(grow)])

        local = offs - buf_start
        acc_local = offs - acc_start
        for c, chain in enumerate(chains):
            views = np.lib.stride_tricks.sliding_window_view(buf[:, c], size)
            out = chain.process(views[local], offs, size)
            column = acc[:, c]
            for row, pos in enumerate(acc_local):
                column[pos : pos + size] += out[row]
        for pos in acc_local:
            nrm[pos : pos + size] += window_sq

        done += len(offs)
        is_last = batch_begin + batch_frames >= total
        final_end = ctx_end if is_last else min(ctx_end, int(offs[-1]) + hop)
        if final_end > emitted:
            a, b = emitted - acc_start, final_end - acc_start
            original = buf[emitted - buf_start : final_end - buf_start]
            norm = nrm[a:b, None]
            safe = np.where(norm > 1e-12, norm, 1.0)
            treated = np.where(norm > 1e-12, acc[a:b] / safe, original)
            yield emitted, treated, original.copy()
            emitted = final_end
        # Drop what no future frame can touch.
        next_off = int(offs[-1]) + hop
        keep_from = min(next_off, emitted)
        if keep_from > acc_start:
            cut = keep_from - acc_start
            acc, nrm, acc_start = acc[cut:], nrm[cut:], keep_from
        if next_off > buf_start:
            cut = min(next_off - buf_start, buf.shape[0])
            buf, buf_start = buf[cut:], buf_start + cut
        if progress is not None:
            progress(done, total)

    if emitted < ctx_end:  # only when there are no frames at all
        raise ValueError("Empty STFT context.")


def quantize_pcm16(values: np.ndarray) -> tuple[np.ndarray, int]:
    """Round half-to-even like Python's round(), clip to int16 and count clipped samples."""
    rounded = np.rint(values)
    clipped = int(np.count_nonzero((rounded < -32768) | (rounded > 32767)))
    return np.clip(rounded, -32768, 32767).astype("<i2"), clipped


def quantize_pcm(values: np.ndarray, sample_width: int) -> tuple[bytes, int]:
    """Quantize float samples in 16-bit units to little-endian PCM of `sample_width` bytes.

    Returns (bytes, clipped_count). 16-bit output is identical to quantize_pcm16.
    """
    if sample_width == 2:
        pcm, clipped = quantize_pcm16(values)
        return pcm.tobytes(), clipped
    if sample_width not in (3, 4):
        raise ValueError("sample_width must be 2, 3 or 4 bytes.")
    bits = 8 * sample_width
    low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    rounded = np.rint(np.asarray(values, dtype=np.float64) * float(1 << (bits - 16)))
    clipped = int(np.count_nonzero((rounded < low) | (rounded > high)))
    ints = np.clip(rounded, low, high).astype("<i4")
    if sample_width == 4:
        return ints.tobytes(), clipped
    return np.ascontiguousarray(ints.reshape(-1, 1).view(np.uint8)[:, :3]).tobytes(), clipped


def pcm16_block(raw: bytes, channels: int) -> np.ndarray:
    """Decode little-endian interleaved PCM16 bytes into float64 (frames, channels)."""
    return np.frombuffer(raw, dtype="<i2").reshape(-1, channels).astype(np.float64)


def pcm_block(raw: bytes, channels: int, sample_width: int) -> np.ndarray:
    """Decode interleaved integer PCM into float64 (frames, channels) in 16-bit units.

    A 24-bit sample of value v becomes v / 256, so noise profiles, gains and
    clipping thresholds keep the same meaning for every bit depth.
    """
    if sample_width == 2:
        return pcm16_block(raw, channels)
    if sample_width == 4:
        ints = np.frombuffer(raw, dtype="<i4")
    elif sample_width == 3:
        bytes3 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = bytes3[:, 0] | (bytes3[:, 1] << 8) | (bytes3[:, 2] << 16)
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
    else:
        raise ValueError("sample_width must be 2, 3 or 4 bytes.")
    return (ints.astype(np.float64) / float(1 << (8 * sample_width - 16))).reshape(-1, channels)


def spectrum_magnitudes(frames: np.ndarray, size: int, full_scale: float) -> np.ndarray:
    """Hann-windowed |rfft| normalized so a full-scale sine peaks near 1.0."""
    window = hann(size)
    hann_sum = float(np.sum(window))
    mags = np.abs(np.fft.rfft(frames * window, axis=1))
    mags *= 2.0 / (hann_sum * full_scale)
    mags[:, 0] *= 0.5
    mags[:, -1] *= 0.5
    return mags


def quantize_db_u8(mags: np.ndarray, drange_db: float, min_mag: float) -> bytes:
    """Map linear magnitudes to uint8 over [-drange_db, 0] dB, row-major."""
    db = 20.0 * np.log10(np.maximum(mags, min_mag))
    q = np.rint((db + drange_db) * (255.0 / drange_db))
    q = np.where(db <= -drange_db, 0.0, np.where(db >= 0.0, 255.0, np.clip(q, 0.0, 255.0)))
    return q.astype(np.uint8).tobytes()
