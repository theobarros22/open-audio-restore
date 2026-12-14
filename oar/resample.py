"""Band-limited random-access sample-rate conversion (Kaiser-windowed sinc, polyphase)."""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from math import gcd

import numpy as np

ZERO_CROSSINGS = 32
KAISER_BETA = 9.0
ROLLOFF = 0.95

ReadFn = Callable[[int, int], np.ndarray]


@lru_cache(maxsize=16)
def _table(up: int, down: int) -> tuple[np.ndarray, int]:
    """Polyphase table [up, taps] and the tap offset for output phase ``p``.

    Output ``n`` sits at input position ``t = n * down / up``; with
    ``base = floor(t)`` and ``p = (n * down) % up`` it is
    ``sum_k table[p, k] * x[base - half + 1 + k]``.
    """
    cutoff = ROLLOFF * min(1.0, up / down)  # relative to the input Nyquist
    half = int(np.ceil(ZERO_CROSSINGS / cutoff))
    k = np.arange(-half + 1, half + 1, dtype=np.float64)  # tap offsets from base
    frac = np.arange(up, dtype=np.float64)[:, None] / up
    tau = k[None, :] - frac  # x index minus exact position
    window = np.i0(KAISER_BETA * np.sqrt(np.clip(1.0 - (tau / half) ** 2, 0.0, 1.0))) / np.i0(KAISER_BETA)
    table = cutoff * np.sinc(cutoff * tau) * window
    return table.astype(np.float64), half


def ratio(src_rate: int, dst_rate: int) -> tuple[int, int]:
    g = gcd(src_rate, dst_rate)
    return dst_rate // g, src_rate // g


def output_length(n_in: int, src_rate: int, dst_rate: int) -> int:
    up, down = ratio(src_rate, dst_rate)
    return -(-n_in * up // down)  # ceil


def resample_range(read: ReadFn, src_rate: int, dst_rate: int, start: int, stop: int) -> np.ndarray:
    """Return output samples ``[start, stop)`` of ``read`` converted to ``dst_rate``.

    ``read(a, b)`` must return input samples ``[a, b)`` with zeros outside the
    signal. Every output sample depends only on a finite input neighbourhood,
    so arbitrary ranges can be computed independently and agree exactly.
    """
    if stop <= start:
        return np.zeros(0, dtype=np.float64)
    up, down = ratio(src_rate, dst_rate)
    if up == down:
        return np.asarray(read(start, stop), dtype=np.float64)
    table, half = _table(up, down)
    n = np.arange(start, stop, dtype=np.int64)
    pos = n * down
    base = pos // up
    phase = pos % up
    lo = int(base[0]) - half + 1
    hi = int(base[-1]) + half + 1
    x = np.asarray(read(lo, hi), dtype=np.float64)
    out = np.empty(len(n), dtype=np.float64)
    step = 8192
    taps = table.shape[1]
    for s in range(0, len(n), step):
        b = base[s : s + step] - lo - half + 1
        idx = b[:, None] + np.arange(taps)[None, :]
        out[s : s + step] = np.einsum("ij,ij->i", x[idx], table[phase[s : s + step]])
    return out


def zero_padded_reader(signal: np.ndarray) -> ReadFn:
    """Reader over an in-memory array with zeros outside ``[0, len)``."""

    def read(a: int, b: int) -> np.ndarray:
        out = np.zeros(b - a, dtype=np.float64)
        lo, hi = max(a, 0), min(b, len(signal))
        if hi > lo:
            out[lo - a : hi - a] = signal[lo:hi]
        return out

    return read
