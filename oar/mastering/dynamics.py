"""De-esser and true-peak lookahead limiter (streaming, numpy only).

Both processors work on full-scale float64 blocks (frames, channels) and are
driven by `oar.mastering.chain`, which hands them each chunk with extra
context samples on both sides. They keep only small recursive state between
chunks, so files of any length run in bounded memory, and the result does not
depend on the chunk size.

Ideas consulted: storytold/soundcraft crates/dsp/src/dynamics.rs
(MIT/Apache-2.0). No code was copied; the designs below are standard
textbook structures implemented independently.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from oar.mastering.loudness import true_peak_factor, true_peak_polyphase


def _db_to_gain(db):
    return np.power(10.0, np.asarray(db) / 20.0)


# --------------------------------------------------------------------------- de-esser


@lru_cache(maxsize=16)
def bandpass_fir(rate_hz: int, low_hz: float, high_hz: float, taps: int) -> np.ndarray:
    """Linear-phase band-pass FIR (odd length, Kaiser window), unity gain in the passband."""
    n = np.arange(taps) - (taps - 1) / 2
    nyq = rate_hz / 2
    hi = min(high_hz, nyq * 0.98) / rate_hz
    lo = low_hz / rate_hz
    h = 2 * hi * np.sinc(2 * hi * n) - 2 * lo * np.sinc(2 * lo * n)
    h *= np.kaiser(taps, 8.0)
    centre = (lo + hi) / 2  # normalize so the band centre has unity gain
    response = abs(np.sum(h * np.exp(-2j * np.pi * centre * np.arange(taps))))
    h = h / response
    h.setflags(write=False)
    return h


@dataclass(frozen=True)
class DeesserSettings:
    low_hz: float = 5000.0
    high_hz: float = 10000.0
    threshold_db: float = -30.0      # band RMS (dBFS) above which reduction starts
    ratio: float = 4.0
    max_reduction_db: float = 10.0
    attack_ms: float = 1.0
    release_ms: float = 60.0

    def validate(self, rate_hz: int) -> None:
        if not 1000 <= self.low_hz < self.high_hz:
            raise ValueError("De-esser band must satisfy 1000 <= low < high (Hz).")
        if self.low_hz >= rate_hz / 2 * 0.9:
            raise ValueError("De-esser band is above the Nyquist frequency of this file.")
        if not -80 <= self.threshold_db <= 0:
            raise ValueError("De-esser threshold must be between -80 and 0 dBFS.")
        if not 1 < self.ratio <= 100:
            raise ValueError("De-esser ratio must be above 1 and at most 100.")
        if not 0 < self.max_reduction_db <= 40:
            raise ValueError("De-esser max reduction must be between 0 and 40 dB.")
        if self.attack_ms <= 0 or self.release_ms <= 0:
            raise ValueError("Attack and release must be positive.")


class Deesser:
    """Split-band de-esser.

    The sibilance band is isolated with a linear-phase band-pass, so
    `x - band` is exactly the rest of the signal and only the band is turned
    down: out = x + (g - 1) * band. Detection is the stereo-linked RMS of the
    band over 32-sample frames, a static curve (threshold, ratio, max
    reduction) and attack/release smoothing in dB. Gain ramps linearly
    inside each frame, which avoids zipper noise.
    """

    FRAME = 32

    def __init__(self, rate_hz: int, channels: int, settings: DeesserSettings = DeesserSettings()) -> None:
        settings.validate(rate_hz)
        self.rate_hz = rate_hz
        self.channels = channels
        self.settings = settings
        taps = int(round(rate_hz * 0.004)) | 1  # ~4 ms: transition band of a few hundred Hz
        self.fir = bandpass_fir(rate_hz, settings.low_hz, settings.high_hz, taps)
        self.context_before = taps // 2
        self.context_after = taps // 2
        frame_s = self.FRAME / rate_hz
        self._attack = math.exp(-frame_s / (settings.attack_ms / 1000))
        self._release = math.exp(-frame_s / (settings.release_ms / 1000))
        self._state_db = 0.0   # smoothed reduction, <= 0
        self._prev_gain = 1.0
        self.max_reduction_seen_db = 0.0

    def process(self, ext: np.ndarray, frames: int) -> np.ndarray:
        """`ext` = context_before + frames + context_after samples. Returns `frames` samples."""
        if frames % self.FRAME:
            raise ValueError("Chunk length must be a multiple of the de-esser frame.")
        taps = len(self.fir)
        nfft = 1 << (ext.shape[0] + taps - 2).bit_length()
        band_full = np.fft.irfft(np.fft.rfft(ext, nfft, axis=0) * np.fft.rfft(self.fir, nfft)[:, None], nfft, axis=0)
        # 'valid' alignment: output index k corresponds to ext index k + taps // 2.
        band = band_full[taps - 1:taps - 1 + frames]
        x = ext[self.context_before:self.context_before + frames]

        s = self.settings
        k = frames // self.FRAME
        power = np.mean(band.reshape(k, self.FRAME, -1) ** 2, axis=1)  # (k, channels)
        level_db = 10 * np.log10(np.maximum(np.max(power, axis=1), 1e-20))  # stereo link
        over = level_db - s.threshold_db
        target = -np.minimum(np.maximum(over, 0.0) * (1 - 1 / s.ratio), s.max_reduction_db)

        smoothed = np.empty(k)
        state = self._state_db
        att, rel = self._attack, self._release
        for i, t in enumerate(target.tolist()):
            coeff = att if t < state else rel
            state = coeff * state + (1 - coeff) * t
            smoothed[i] = state
        self._state_db = state
        if k:
            self.max_reduction_seen_db = min(self.max_reduction_seen_db, float(np.min(smoothed)))

        gains = _db_to_gain(smoothed)
        starts = np.concatenate([[self._prev_gain], gains[:-1]])
        ramp = (np.arange(1, self.FRAME + 1) / self.FRAME)[None, :]
        per_sample = (starts[:, None] + (gains - starts)[:, None] * ramp).reshape(-1)
        self._prev_gain = float(gains[-1]) if k else self._prev_gain
        return x + (per_sample[:, None] - 1.0) * band


# --------------------------------------------------------------------------- limiter


@dataclass(frozen=True)
class LimiterSettings:
    ceiling_dbtp: float = -1.0
    lookahead_ms: float = 1.5
    release_ms: float = 100.0   # time to recover 6 dB of gain reduction
    input_gain_db: float = 0.0

    def validate(self) -> None:
        if not -20 <= self.ceiling_dbtp <= 0:
            raise ValueError("Limiter ceiling must be between -20 and 0 dBTP.")
        if not 0.5 <= self.lookahead_ms <= 20:
            raise ValueError("Limiter lookahead must be between 0.5 and 20 ms.")
        if not 1 <= self.release_ms <= 5000:
            raise ValueError("Limiter release must be between 1 and 5000 ms.")
        if not -24 <= self.input_gain_db <= 24:
            raise ValueError("Limiter input gain must be between -24 and +24 dB.")


class TruePeakLimiter:
    """Stereo-linked lookahead limiter that holds the *true peak* under a ceiling.

    1. Required gain per sample from a 4x-oversampled peak estimate (the
       BS.1770 interpolator), so inter-sample overs are caught.
    2. Forward sliding minimum over the lookahead window: the gain is fully
       down before the peak arrives.
    3. Release: gain recovers at a constant dB rate (vectorized as a running
       minimum, so no per-sample Python loop).
    4. Box smoothing over the lookahead window. Because every value averaged
       at a peak is already at or below the gain that peak needs, smoothing
       never lets the peak through (classic min-hold + moving-average design).

    Peaks are estimated by two interpolators (see __init__) plus a 0.1 dB
    margin, so the ceiling holds both for ideal reconstruction and for
    BS.1770 meters such as ffmpeg ebur128.
    """

    MARGIN_DB = 0.1

    def __init__(self, rate_hz: int, channels: int, settings: LimiterSettings = LimiterSettings()) -> None:
        settings.validate()
        self.rate_hz = rate_hz
        self.channels = channels
        self.settings = settings
        self.lookahead = max(2, int(round(settings.lookahead_ms * rate_hz / 1000)))
        # Two detectors, and the limiter obeys the higher one:
        # * an accurate 8x interpolator (96 taps/phase, flat to 0.47 fs), within
        #   0.06 dB of ideal sinc reconstruction up to 0.48 fs;
        # * the BS.1770 4x meter interpolator, which over-reads dense content
        #   near Nyquist by up to ~0.3 dB. Delivery checks (ffmpeg ebur128,
        #   loudnorm, this project's meter) use that kind of meter, so the
        #   output must pass it too.
        meter_factor = true_peak_factor(rate_hz)
        self._detectors = [true_peak_polyphase(2 * meter_factor, 96, 0.5, 7.0)]
        if meter_factor > 1:
            self._detectors.append(true_peak_polyphase(meter_factor))
        self._taps = max(d.shape[0] for d in self._detectors)
        half = self._taps // 2
        # Context needed: interpolator support + lookahead for the min + box history.
        self.context_before = 2 * self.lookahead + half + 2
        self.context_after = self.lookahead + half + 2
        self._ceiling = 10 ** ((settings.ceiling_dbtp - self.MARGIN_DB) / 20)
        self._input_gain = 10 ** (settings.input_gain_db / 20)
        self._release_db_per_sample = 6.0 / (settings.release_ms / 1000 * rate_hz)
        self._r_prev_db = 0.0
        self._r_hist: np.ndarray | None = None   # last L-1 release-stage gains (linear)
        self.max_reduction_seen_db = 0.0

    def _peak_estimate(self, ext: np.ndarray) -> np.ndarray:
        """Per-sample stereo-linked true-peak estimate for every ext index (edges padded)."""
        peak = np.max(np.abs(ext), axis=1)
        for poly in self._detectors:
            taps = poly.shape[0]
            centre = taps // 2
            padded = np.concatenate([np.zeros((taps - 1, ext.shape[1])), ext], axis=0)
            for c in range(ext.shape[1]):
                windows = np.lib.stride_tricks.sliding_window_view(padded[:, c], taps)
                up = np.max(np.abs(windows @ poly), axis=1)
                # Window i ends at ext index i; its interpolation centre is `centre` samples earlier.
                aligned = np.zeros_like(up)
                aligned[:len(up) - centre] = up[centre:]
                # Interpolated points lie between n and n+1: cover both neighbours.
                peak = np.maximum(peak, aligned)
                peak[1:] = np.maximum(peak[1:], aligned[:-1])
        return peak

    def _release(self, hold: np.ndarray, prev_db: float) -> tuple[np.ndarray, float]:
        """r[n] = min(hold[n], r[n-1] + step), capped at 0 dB, vectorized as a running minimum."""
        step = self._release_db_per_sample
        hold_db = 20 * np.log10(np.maximum(hold, 1e-30))
        if len(hold_db) == 0:
            return hold_db, prev_db
        idx = np.arange(len(hold_db))
        running = np.minimum.accumulate(hold_db - idx * step)
        r_db = np.minimum(np.minimum(running, prev_db + step) + idx * step, 0.0)
        return r_db, float(r_db[-1])

    def process(self, ext: np.ndarray, frames: int) -> np.ndarray:
        L = self.lookahead
        ext = ext * self._input_gain
        peak = self._peak_estimate(ext)
        with np.errstate(divide="ignore"):
            need = np.minimum(1.0, self._ceiling / np.maximum(peak, 1e-30))
        a = self.context_before
        # Forward min over [n, n+L-1], for n in [a-(L-1), a+frames).
        lo = a - (L - 1)
        window = np.lib.stride_tricks.sliding_window_view(need[lo:a + frames + L - 1], L)
        hold = np.min(window, axis=1)            # len frames + L - 1, index 0 = ext index lo
        if self._r_hist is None:
            # First chunk: the L-1 positions before the file start look ahead into
            # it, so their gain already ramps down for an early peak.
            pre_db, self._r_prev_db = self._release(hold[:L - 1], 0.0)
            self._r_hist = _db_to_gain(pre_db)
        r_db, self._r_prev_db = self._release(hold[L - 1:], self._r_prev_db)  # ext [a, a+frames)
        r = _db_to_gain(r_db)
        # Box average over the last L release-stage values (history carried between chunks).
        seq = np.concatenate([self._r_hist, r])
        csum = np.concatenate([[0.0], np.cumsum(seq)])
        gain = (csum[L:] - csum[:-L]) / L
        self._r_hist = seq[-(L - 1):]
        self.max_reduction_seen_db = min(self.max_reduction_seen_db, float(20 * np.log10(max(np.min(gain), 1e-30))))
        return ext[a:a + frames] * gain[:, None]
