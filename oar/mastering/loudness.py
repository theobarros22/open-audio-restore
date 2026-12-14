"""ITU-R BS.1770-4 / EBU R128 loudness and true-peak meter (streaming, numpy only).

Measures, for mono or stereo PCM:

* momentary loudness (400 ms window) and short-term loudness (3 s window),
  both updated every 100 ms, in LUFS;
* integrated (gated) loudness, BS.1770-4: absolute gate -70 LUFS and relative
  gate -10 LU, over 400 ms blocks with 75 % overlap;
* loudness range (LRA), EBU Tech 3342: short-term values, absolute gate
  -70 LUFS, relative gate -20 LU, 95th minus 10th percentile;
* true peak (dBTP), BS.1770-4 Annex 2: 4x oversampling below 96 kHz
  (2x below 192 kHz, none above), polyphase windowed-sinc interpolator;
* sample peak (dBFS).

Implementation notes
--------------------
K-weighting is the BS.1770 two-stage filter (high shelf + RLB high pass) with
coefficients recomputed for any sample rate from the analog prototype, the
same derivation libebur128 and pyloudnorm use. It runs as an FIR of the
cascaded IIR impulse response (truncated after 0.5 s, where the tail is
below 1e-40 of the main lobe), applied by FFT overlap-save. That keeps the
meter vectorized in numpy without scipy and matches the recursive filter to
double precision for practical purposes.

Mono is measured with channel weight 1.0 (as ffmpeg ebur128 and pyloudnorm
do); a stereo signal with identical channels therefore reads 3 LU above the
same signal stored as mono, as BS.1770 specifies.

Idea credit: storytold/soundcraft crates/dsp/src/meter.rs (MIT/Apache-2.0) was
consulted as a reference design. No code was copied; this is an independent
numpy implementation of the published ITU/EBU specifications.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from oar.audio_io import DEFAULT_BLOCK_FRAMES, probe, read_blocks
from oar.dsp import pcm_block
from oar.mastering import FULL_SCALE_16

ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = -10.0
LRA_RELATIVE_GATE_LU = -20.0
LUFS_OFFSET = -0.691
IR_SECONDS = 0.5
TRUE_PEAK_TAPS_PER_PHASE = 48


# --------------------------------------------------------------------------- filters


def k_weighting_biquads(rate_hz: int) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Return ((b, a), (b, a)) for the BS.1770 shelf and RLB high pass at `rate_hz`."""
    # Stage 1: high shelf (head acoustic effect).
    f0 = 1681.974450955533
    gain_db = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / rate_hz)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf_b = np.array([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    shelf_a = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
    # Stage 2: RLB high pass.
    f0 = 38.13547087602444
    q = 0.5003270373238773
    k = math.tan(math.pi * f0 / rate_hz)
    a0 = 1.0 + k / q + k * k
    hp_b = np.array([1.0, -2.0, 1.0])
    hp_a = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
    return (shelf_b, shelf_a), (hp_b, hp_a)


def _biquad_impulse(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x)
    x1 = x2 = y1 = y2 = 0.0
    b0, b1, b2 = (float(v) for v in b)
    _, a1, a2 = (float(v) for v in a)
    for i, xi in enumerate(x.tolist()):
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, xi, y1, yi
        y[i] = yi
    return y


@lru_cache(maxsize=16)
def k_weighting_ir(rate_hz: int) -> np.ndarray:
    """Impulse response of the cascaded K-weighting filter (read-only array)."""
    length = max(1024, int(round(IR_SECONDS * rate_hz)))
    impulse = np.zeros(length)
    impulse[0] = 1.0
    out = impulse
    for b, a in k_weighting_biquads(rate_hz):
        out = _biquad_impulse(b, a, out)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=32)
def _ir_spectrum(rate_hz: int, nfft: int) -> np.ndarray:
    return np.fft.rfft(k_weighting_ir(rate_hz), nfft)


def true_peak_factor(rate_hz: int) -> int:
    if rate_hz < 96000:
        return 4
    if rate_hz < 192000:
        return 2
    return 1


@lru_cache(maxsize=8)
def true_peak_polyphase(factor: int, taps_per_phase: int = TRUE_PEAK_TAPS_PER_PHASE,
                        cutoff: float = 0.485, beta: float = 9.0) -> np.ndarray:
    """Polyphase interpolator matrix (taps_per_phase, factor), Kaiser-windowed sinc.

    Column p yields the output at fractional position p / factor. The
    prototype is normalized to unity DC gain after interpolation.
    """
    n = factor * taps_per_phase
    # Centre on an original-sample position so phase 0 reproduces the input
    # samples and the oversampled grid lands exactly on k / factor offsets.
    # (A centre between taps would shift the grid by 1 / (2 * factor) sample
    # and under-read a 45-degree fs/4 sine by 0.17 dB.)
    centre = n // 2
    t = (np.arange(n) - centre) / factor
    # `cutoff` is a fraction of the original sample rate; 0.485 keeps the
    # passband flat to ~0.45 fs.
    proto = 2 * cutoff * np.sinc(2 * cutoff * t) * np.kaiser(n + 1, beta)[:n]
    proto = proto * (factor / proto.sum())
    phases = proto.reshape(taps_per_phase, factor)  # row k, col p -> proto[k*factor + p]
    # Flip taps so a sliding window (oldest -> newest) dotted with a column filters.
    phases = phases[::-1, :].copy()
    phases.setflags(write=False)
    return phases


# --------------------------------------------------------------------------- report


def _to_lufs(power: float) -> float:
    return LUFS_OFFSET + 10.0 * math.log10(power) if power > 0 else float("-inf")


def _to_db(peak: float) -> float:
    return 20.0 * math.log10(peak) if peak > 0 else float("-inf")


def _finite_or_none(value: float) -> float | None:
    return None if not math.isfinite(value) else round(value, 2)


@dataclass(frozen=True)
class LoudnessReport:
    rate_hz: int
    channels: int
    frames: int
    integrated_lufs: float
    loudness_range_lu: float
    momentary_max_lufs: float
    short_term_max_lufs: float
    true_peak_dbtp: float
    true_peak_dbtp_per_channel: tuple[float, ...]
    sample_peak_dbfs: float
    momentary_lufs: np.ndarray = field(repr=False, compare=False)
    short_term_lufs: np.ndarray = field(repr=False, compare=False)
    elapsed_s: float = 0.0

    @property
    def duration_s(self) -> float:
        return self.frames / self.rate_hz

    def gain_to_target(self, target_lufs: float) -> float | None:
        """dB of static gain that would bring the integrated loudness to `target_lufs`."""
        if not math.isfinite(self.integrated_lufs):
            return None
        return target_lufs - self.integrated_lufs

    def to_dict(self) -> dict[str, Any]:
        return {
            "rate_hz": self.rate_hz,
            "channels": self.channels,
            "duration_s": round(self.duration_s, 3),
            "integrated_lufs": _finite_or_none(self.integrated_lufs),
            "loudness_range_lu": round(self.loudness_range_lu, 2),
            "momentary_max_lufs": _finite_or_none(self.momentary_max_lufs),
            "short_term_max_lufs": _finite_or_none(self.short_term_max_lufs),
            "true_peak_dbtp": _finite_or_none(self.true_peak_dbtp),
            "true_peak_dbtp_per_channel": [_finite_or_none(v) for v in self.true_peak_dbtp_per_channel],
            "sample_peak_dbfs": _finite_or_none(self.sample_peak_dbfs),
            "true_peak_oversampling": true_peak_factor(self.rate_hz),
            "elapsed_s": round(self.elapsed_s, 4),
            "rtf": round(self.elapsed_s / self.duration_s, 5) if self.frames else None,
        }


# --------------------------------------------------------------------------- meter


class LoudnessMeter:
    """Streaming BS.1770-4 meter. Feed float blocks (frames, channels) in full-scale units."""

    def __init__(self, rate_hz: int, channels: int, *, true_peak: bool = True) -> None:
        if not isinstance(rate_hz, int) or rate_hz < 8000:
            raise ValueError("rate_hz must be an integer of at least 8000.")
        if channels not in (1, 2):
            raise ValueError("Only mono and stereo are supported.")
        self.rate_hz = rate_hz
        self.channels = channels
        self._ir = k_weighting_ir(rate_hz)
        self._history = np.zeros((len(self._ir) - 1, channels))
        self._sub = int(round(rate_hz / 10))  # 100 ms
        self._pending = np.zeros(0)
        self._energies: list[np.ndarray] = []
        self._frames = 0
        self._sample_peak = np.zeros(channels)
        self._true_peak_enabled = true_peak
        self._tp_factor = true_peak_factor(rate_hz)
        self._tp_matrix = true_peak_polyphase(self._tp_factor) if self._tp_factor > 1 else None
        taps = self._tp_matrix.shape[0] if self._tp_matrix is not None else 1
        self._tp_history = np.zeros((taps - 1, channels))
        self._true_peak = np.zeros(channels)
        self._elapsed = 0.0

    # -- feeding -----------------------------------------------------------------
    def process(self, block: np.ndarray) -> None:
        started = time.perf_counter()
        block = np.asarray(block, dtype=np.float64)
        if block.ndim == 1:
            block = block[:, None]
        if block.ndim != 2 or block.shape[1] != self.channels:
            raise ValueError("Block must have shape (frames, channels).")
        n = block.shape[0]
        if n == 0:
            return
        self._frames += n
        self._sample_peak = np.maximum(self._sample_peak, np.max(np.abs(block), axis=0))

        # K-weighting by FFT overlap-save (filter state = input history).
        m = len(self._ir)
        extended = np.concatenate([self._history, block], axis=0)
        nfft = 1 << (extended.shape[0] - 1).bit_length()
        spectrum = np.fft.rfft(extended, nfft, axis=0) * _ir_spectrum(self.rate_hz, nfft)[:, None]
        weighted = np.fft.irfft(spectrum, nfft, axis=0)[m - 1:m - 1 + n]
        self._history = extended[-(m - 1):]

        power = np.sum(weighted * weighted, axis=1)  # channel weights are 1.0 for L/R/mono
        pending = np.concatenate([self._pending, power])
        full = len(pending) // self._sub
        if full:
            self._energies.append(pending[: full * self._sub].reshape(full, self._sub).sum(axis=1))
        self._pending = pending[full * self._sub:]

        if self._true_peak_enabled and self._tp_matrix is not None:
            taps = self._tp_matrix.shape[0]
            tp_in = np.concatenate([self._tp_history, block], axis=0)
            for c in range(self.channels):
                windows = np.lib.stride_tricks.sliding_window_view(tp_in[:, c], taps)
                peak = float(np.max(np.abs(windows @ self._tp_matrix)))
                self._true_peak[c] = max(self._true_peak[c], peak)
            self._tp_history = tp_in[-(taps - 1):]
        self._elapsed += time.perf_counter() - started

    # -- results -----------------------------------------------------------------
    def _flush_true_peak(self) -> np.ndarray:
        """Run the interpolator over the trailing zeros so the last samples are covered."""
        peaks = self._true_peak.copy()
        if self._true_peak_enabled and self._tp_matrix is not None:
            taps = self._tp_matrix.shape[0]
            tail = np.concatenate([self._tp_history, np.zeros((taps - 1, self.channels))], axis=0)
            for c in range(self.channels):
                windows = np.lib.stride_tricks.sliding_window_view(tail[:, c], taps)
                peaks[c] = max(peaks[c], float(np.max(np.abs(windows @ self._tp_matrix))))
        return np.maximum(peaks, self._sample_peak)

    def _block_series(self, subblocks: int) -> np.ndarray:
        energies = np.concatenate(self._energies) if self._energies else np.zeros(0)
        if len(energies) < subblocks:
            return np.zeros(0)
        csum = np.concatenate([[0.0], np.cumsum(energies)])
        return (csum[subblocks:] - csum[:-subblocks]) / (subblocks * self._sub)

    def result(self) -> LoudnessReport:
        started = time.perf_counter()
        momentary_power = self._block_series(4)
        short_power = self._block_series(30)
        momentary = LUFS_OFFSET + 10 * np.log10(np.maximum(momentary_power, 1e-300))
        short = LUFS_OFFSET + 10 * np.log10(np.maximum(short_power, 1e-300))
        momentary[momentary_power <= 0] = -np.inf
        short[short_power <= 0] = -np.inf

        integrated = integrated_from_blocks(momentary_power)
        lra = loudness_range_from_short_term(short_power)
        tp = self._flush_true_peak() if self._true_peak_enabled else self._sample_peak
        tp_db = tuple(_to_db(float(v)) for v in tp)
        self._elapsed += time.perf_counter() - started
        return LoudnessReport(
            rate_hz=self.rate_hz,
            channels=self.channels,
            frames=self._frames,
            integrated_lufs=integrated,
            loudness_range_lu=lra,
            momentary_max_lufs=float(np.max(momentary)) if len(momentary) else float("-inf"),
            short_term_max_lufs=float(np.max(short)) if len(short) else float("-inf"),
            true_peak_dbtp=max(tp_db),
            true_peak_dbtp_per_channel=tp_db,
            sample_peak_dbfs=_to_db(float(np.max(self._sample_peak))),
            momentary_lufs=momentary,
            short_term_lufs=short,
            elapsed_s=self._elapsed,
        )


def integrated_from_blocks(block_power: np.ndarray) -> float:
    """BS.1770-4 two-stage gated loudness from 400 ms block mean-square powers."""
    if len(block_power) == 0:
        return float("-inf")
    loud = LUFS_OFFSET + 10 * np.log10(np.maximum(block_power, 1e-300))
    above_abs = block_power[(block_power > 0) & (loud > ABSOLUTE_GATE_LUFS)]
    if len(above_abs) == 0:
        return float("-inf")
    relative_gate = _to_lufs(float(np.mean(above_abs))) + RELATIVE_GATE_LU
    loud_abs = LUFS_OFFSET + 10 * np.log10(above_abs)
    gated = above_abs[loud_abs > relative_gate]
    return _to_lufs(float(np.mean(gated))) if len(gated) else float("-inf")


def loudness_range_from_short_term(short_power: np.ndarray) -> float:
    """EBU Tech 3342 loudness range from 3 s short-term mean-square powers."""
    if len(short_power) == 0:
        return 0.0
    loud = LUFS_OFFSET + 10 * np.log10(np.maximum(short_power, 1e-300))
    keep = (short_power > 0) & (loud > ABSOLUTE_GATE_LUFS)
    if not np.any(keep):
        return 0.0
    gate = _to_lufs(float(np.mean(short_power[keep]))) + LRA_RELATIVE_GATE_LU
    values = np.sort(loud[keep & (loud > gate)])
    if len(values) < 2:
        return 0.0
    # Nearest-rank percentiles, as libebur128 does.
    lo = values[int((len(values) - 1) * 0.10 + 0.5)]
    hi = values[int((len(values) - 1) * 0.95 + 0.5)]
    return float(hi - lo)


def measure_samples(samples: np.ndarray, rate_hz: int, *, block_frames: int = DEFAULT_BLOCK_FRAMES,
                    true_peak: bool = True) -> LoudnessReport:
    """Measure an in-memory signal in full-scale units, shape (frames,) or (frames, channels)."""
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    meter = LoudnessMeter(rate_hz, data.shape[1], true_peak=true_peak)
    for start in range(0, data.shape[0], block_frames):
        meter.process(data[start:start + block_frames])
    return meter.result()


def measure_file(path: Path | str, *, block_frames: int = DEFAULT_BLOCK_FRAMES,
                 true_peak: bool = True) -> LoudnessReport:
    """Measure a mono/stereo 16/24/32-bit PCM WAV without loading it whole."""
    info = probe(path)
    meter = LoudnessMeter(info.rate_hz, info.channels, true_peak=true_peak)
    for block in read_blocks(path, block_frames=block_frames):
        meter.process(pcm_block(block.raw, info.channels, info.sample_width) / FULL_SCALE_16)
    return meter.result()
