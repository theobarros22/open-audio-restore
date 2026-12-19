"""Static linear-phase EQ (no phase smear, no pre-ring at moderate gains).

Bands use the RBJ cookbook *magnitude* responses (peak, low/high shelf,
high-pass); the combined curve becomes one linear-phase FIR by frequency
sampling and is applied with FFT convolution. Latency is compensated, so the
output lines up sample-for-sample with the input.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Band:
    kind: str          # "peak" | "low_shelf" | "high_shelf" | "high_pass"
    freq_hz: float
    gain_db: float = 0.0
    q: float = 0.707

    def validate(self, rate_hz: int) -> None:
        if self.kind not in ("peak", "low_shelf", "high_shelf", "high_pass"):
            raise ValueError(f"Unknown EQ band kind: {self.kind}")
        if not 10 <= self.freq_hz < rate_hz / 2:
            raise ValueError("EQ frequency must be between 10 Hz and Nyquist.")
        if not -18 <= self.gain_db <= 18:
            raise ValueError("EQ gain must be between -18 and +18 dB.")
        if not 0.1 <= self.q <= 10:
            raise ValueError("EQ Q must be between 0.1 and 10.")


def _rbj(band: Band, rate_hz: int) -> tuple[np.ndarray, np.ndarray]:
    a_lin = 10 ** (band.gain_db / 40)
    w0 = 2 * np.pi * band.freq_hz / rate_hz
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * band.q)
    if band.kind == "peak":
        b = [1 + alpha * a_lin, -2 * cw, 1 - alpha * a_lin]
        a = [1 + alpha / a_lin, -2 * cw, 1 - alpha / a_lin]
    elif band.kind == "high_pass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    else:
        r = 2 * np.sqrt(a_lin) * alpha
        if band.kind == "high_shelf":
            b = [a_lin * ((a_lin + 1) + (a_lin - 1) * cw + r), -2 * a_lin * ((a_lin - 1) + (a_lin + 1) * cw),
                 a_lin * ((a_lin + 1) + (a_lin - 1) * cw - r)]
            a = [(a_lin + 1) - (a_lin - 1) * cw + r, 2 * ((a_lin - 1) - (a_lin + 1) * cw),
                 (a_lin + 1) - (a_lin - 1) * cw - r]
        else:
            b = [a_lin * ((a_lin + 1) - (a_lin - 1) * cw + r), 2 * a_lin * ((a_lin - 1) - (a_lin + 1) * cw),
                 a_lin * ((a_lin + 1) - (a_lin - 1) * cw - r)]
            a = [(a_lin + 1) + (a_lin - 1) * cw + r, -2 * ((a_lin - 1) + (a_lin + 1) * cw),
                 (a_lin + 1) + (a_lin - 1) * cw - r]
    return np.asarray(b, float), np.asarray(a, float)


def magnitude_db(bands, rate_hz: int, freqs_hz: np.ndarray) -> np.ndarray:
    """Combined magnitude response (dB) of ``bands`` at ``freqs_hz``."""
    z = np.exp(-1j * 2 * np.pi * np.asarray(freqs_hz, float) / rate_hz)
    total = np.zeros(len(z))
    for band in bands:
        band.validate(rate_hz)
        b, a = _rbj(band, rate_hz)
        h = (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
        total += 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    return total


def design_fir(bands, rate_hz: int, taps: int = 4095) -> np.ndarray:
    """Linear-phase FIR (odd length) approximating the combined band curve."""
    if taps % 2 == 0:
        taps += 1
    nfft = 1 << int(np.ceil(np.log2(taps * 4)))
    freqs = np.fft.rfftfreq(nfft, 1 / rate_hz)
    mag = 10 ** (magnitude_db(bands, rate_hz, freqs) / 20)
    ir = np.fft.irfft(mag, nfft)
    ir = np.roll(ir, taps // 2)[:taps] * np.blackman(taps)
    return ir


def apply_fir(samples: np.ndarray, fir: np.ndarray) -> np.ndarray:
    """Zero-latency (delay-compensated) FFT convolution along axis 0."""
    data = np.asarray(samples, dtype=np.float64)
    one_d = data.ndim == 1
    if one_d:
        data = data[:, None]
    n, delay = data.shape[0], len(fir) // 2
    size = 1 << int(np.ceil(np.log2(n + len(fir))))
    spec = np.fft.rfft(fir, size)
    out = np.fft.irfft(np.fft.rfft(data, size, axis=0) * spec[:, None], size, axis=0)[delay:delay + n]
    return out[:, 0] if one_d else out


def equalize(samples: np.ndarray, rate_hz: int, bands, taps: int = 4095) -> np.ndarray:
    return apply_fir(samples, design_fir(bands, rate_hz, taps))


# Presets chosen by listening on real material. Keep the reason next to each.
PRESETS = {
    # SHOW CAMPO SB, 19/12/2026: preferred over the flat restoration ("melhor o
    # J") on the desk feed, which is voice-heavy and dull above 2 kHz.
    "show-presenca": (
        Band("high_pass", 40.0),
        Band("low_shelf", 180.0, -2.0),
        Band("peak", 3000.0, 4.0, 0.8),
        Band("high_shelf", 7000.0, 5.0),
    ),
}


class EqProcessor:
    """Streaming wrapper for ``oar.mastering.chain.Stream`` (frames, channels)."""

    max_reduction_seen_db = 0.0

    def __init__(self, rate_hz: int, channels: int, bands, taps: int = 4095) -> None:
        self.fir = design_fir(tuple(bands), rate_hz, taps)
        half = len(self.fir) // 2
        self.context_before = half
        self.context_after = half
        self.channels = channels
        size = 1 << int(np.ceil(np.log2(65536 + 2 * len(self.fir))))
        self._size = size
        self._spec = np.fft.rfft(self.fir, size)

    def process(self, ext: np.ndarray, frames: int) -> np.ndarray:
        n = ext.shape[0]
        size = self._size if n + len(self.fir) <= self._size else 1 << int(np.ceil(np.log2(n + len(self.fir))))
        spec = self._spec if size == self._size else np.fft.rfft(self.fir, size)
        full = np.fft.irfft(np.fft.rfft(ext, size, axis=0) * spec[:, None], size, axis=0)
        start = len(self.fir) - 1
        return full[start:start + frames]
