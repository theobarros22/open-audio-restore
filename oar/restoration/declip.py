"""Declipper: rebuilds hard-clipped peaks with constrained AR interpolation.

Method (Janssen et al. 1986, with the clipping constraint of Abel & Smith
1991): inside overlapping blocks, the clipped samples are unknowns; we fit an
autoregressive model to the block and choose the unknowns that minimise the
model's prediction error, subject to the physical constraint that a clipped
sample was *at least* as loud as the clip level, with the same sign. Fit and
solve alternate a few times. Reliable (unclipped) samples are never touched,
so on material that is not clipped the output is bit-identical to the input.

This replaces the ad-hoc cubic-spline repair used in the v3-v6 show scripts,
which also treated the loudest unclipped peaks of every 0.5 s window as
"clipped" and rewrote them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DeclipSettings:
    # A sample counts as clipped when |x| >= threshold * channel peak.
    threshold: float = 0.995
    # Ignore isolated samples at full scale: a run must have this many samples.
    min_run: int = 2
    # A clipped run is flat: only samples within this fraction of the peak of
    # their run count (5e-5 ~ 1.6 LSB at 16 bit). Keeps the rounded top of a
    # loud but intact wave out of the mask. Raise it (e.g. 0.01) for clipping
    # that went through MP3/AAC or analog gear.
    flat_tolerance: float = 5e-5
    block: int = 1024
    order: int = 64
    iterations: int = 2
    # Runs longer than this are left alone (too long to rebuild honestly).
    max_run: int = 600
    # Reconstruction may not exceed this many times the clip level (+6 dB).
    # Ground-truth test on the show's camera audio (6.5 % clipped): 4.0 -> 24.3
    # dB SDR, 2.0 -> 24.6 dB; long runs stop overshooting.
    max_gain: float = 2.0


@dataclass
class DeclipReport:
    clip_level: list[float] = field(default_factory=list)
    clipped_fraction: list[float] = field(default_factory=list)
    runs: list[int] = field(default_factory=list)
    longest_run: list[int] = field(default_factory=list)
    skipped_runs: list[int] = field(default_factory=list)
    peak_after: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: [round(float(v), 6) for v in getattr(self, k)] for k in self.__dataclass_fields__}


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def clip_mask(x: np.ndarray, settings: DeclipSettings, peak: float | None = None
              ) -> tuple[np.ndarray, float]:
    """Mask of clipped samples in a 1-D signal, and the clip level found.

    ``peak`` is the channel's peak over the whole file when ``x`` is a chunk.
    """
    if peak is None:
        peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= 0.0:
        return np.zeros(x.shape, bool), 0.0
    level = settings.threshold * peak
    mask = np.abs(x) >= level
    starts, ends = _runs(mask)
    tol = settings.flat_tolerance * peak
    ax = np.abs(x)
    for s, e in zip(starts, ends):
        flat = ax[s:e] >= ax[s:e].max() - tol
        if np.count_nonzero(flat) < settings.min_run:
            mask[s:e] = False
        else:
            mask[s:e] = flat
    return mask, level


def _ar_coefficients(x: np.ndarray, order: int) -> np.ndarray:
    """Prediction-error filter [1, a1..ap] by the autocorrelation method."""
    w = x * np.hanning(len(x))
    n = len(w)
    spec = np.fft.rfft(w, 2 * n)
    r = np.fft.irfft(np.abs(spec) ** 2)[: order + 1]
    if r[0] <= 0:
        return np.r_[1.0, np.zeros(order)]
    r[0] *= 1.0 + 1e-6  # white-noise floor keeps the system well posed
    # Levinson-Durbin
    a = np.zeros(order + 1)
    a[0] = 1.0
    err = r[0]
    for i in range(1, order + 1):
        k = -np.dot(a[:i], r[i:0:-1]) / err
        a[: i + 1] = _lev_step(a, i, k)
        err *= 1.0 - k * k
        if err <= 0:
            break
    return a


def _lev_step(a: np.ndarray, i: int, k: float) -> np.ndarray:
    prev = a[: i + 1].copy()
    return prev + k * prev[::-1]


def _solve_block(x: np.ndarray, miss: np.ndarray, sign: np.ndarray, level: float,
                 settings: DeclipSettings) -> np.ndarray:
    """Constrained least-squares fill of the samples flagged in ``miss``.

    Minimises ||A y||^2 (A = AR prediction-error convolution) over the missing
    samples via the normal equations, whose matrix is the autocorrelation of
    the AR filter (banded Toeplitz). Samples that come out below the clip
    level are pinned to it and the rest re-solved (active set).
    """
    n = len(x)
    p = min(settings.order, max(4, int(np.count_nonzero(~miss)) // 4))
    y = x.copy()
    idx = np.flatnonzero(miss)
    cap = settings.max_gain * level
    for _ in range(settings.iterations):
        a = _ar_coefficients(y, p)
        ra = np.correlate(a, a, mode="full")[p:]  # ra[k] = sum a[l] a[l+k]
        free = idx
        for _active in range(4):
            known = y.copy()
            known[free] = 0.0
            e = _pred_error(known, a, n - p)
            # b[c] = sum_t a[t+p-c] e[t]  for every sample c
            b_all = np.convolve(e, a[::-1], mode="full")
            b = b_all[free]
            lags = np.abs(free[:, None] - free[None, :])
            q = np.where(lags <= p, ra[np.minimum(lags, p)], 0.0)
            q[np.diag_indices_from(q)] *= 1.0 + 1e-9
            try:
                sol = np.linalg.solve(q, -b)
            except np.linalg.LinAlgError:
                sol = np.linalg.lstsq(q, -b, rcond=None)[0]
            y[free] = sol
            bad = sign[free] * sol < level
            if not np.any(bad):
                break
            y[free[bad]] = sign[free[bad]] * level
            free = free[~bad]
            if free.size == 0:
                break
        y[idx] = sign[idx] * np.clip(sign[idx] * y[idx], level, cap)
    return y


def _pred_error(x: np.ndarray, a: np.ndarray, rows: int) -> np.ndarray:
    # e[t] = sum_k a[k] * x[t + p - k],  t = 0..rows-1
    p = len(a) - 1
    full = np.convolve(x, a, mode="full")
    return full[p: p + rows]


def declip_channel(x: np.ndarray, settings: DeclipSettings | None = None, *, peak: float | None = None
                   ) -> tuple[np.ndarray, dict]:
    settings = settings or DeclipSettings()
    x = np.asarray(x, dtype=np.float64)
    mask, level = clip_mask(x, settings, peak)
    return declip_masked(x, mask, level, settings)


def declip_masked(x: np.ndarray, mask: np.ndarray, level: float, settings: DeclipSettings | None = None
                  ) -> tuple[np.ndarray, dict]:
    """Rebuild the samples in ``mask``; each must have been at least ``level`` loud."""
    settings = settings or DeclipSettings()
    x = np.asarray(x, dtype=np.float64)
    mask = np.asarray(mask, bool).copy()
    info = {"clip_level": level, "clipped_fraction": float(mask.mean()) if x.size else 0.0,
            "runs": 0, "longest_run": 0, "skipped_runs": 0}
    if not mask.any() or level <= 0:
        return x.copy(), info
    starts, ends = _runs(mask)
    lengths = ends - starts
    info["runs"] = int(len(starts))
    info["longest_run"] = int(lengths.max())
    for s, e in zip(starts, ends):
        if e - s > settings.max_run:
            mask[s:e] = False
            info["skipped_runs"] += 1
    sign = np.sign(x)
    n = len(x)
    block, hop = settings.block, settings.block // 2
    window = np.hanning(block + 2)[1:-1]
    acc = np.zeros(n)
    wsum = np.zeros(n)
    padded_len = max(block, int(np.ceil((n - block) / hop)) * hop + block) if n > block else block
    xp = np.zeros(padded_len)
    xp[:n] = x
    mp = np.zeros(padded_len, bool)
    mp[:n] = mask
    sp = np.zeros(padded_len)
    sp[:n] = sign
    for start in range(0, padded_len - block + 1, hop):
        m = mp[start:start + block]
        if not m.any():
            continue
        y = _solve_block(xp[start:start + block], m, sp[start:start + block], level, settings)
        stop = min(n, start + block)
        w = window[: stop - start]
        acc[start:stop] += np.where(m[: stop - start], w * y[: stop - start], 0.0)
        wsum[start:stop] += np.where(m[: stop - start], w, 0.0)
    out = x.copy()
    fill = mask & (wsum > 0)
    out[fill] = acc[fill] / wsum[fill]
    return out, info


def declip(samples: np.ndarray, settings: DeclipSettings | None = None, *,
           peaks: list[float] | None = None) -> tuple[np.ndarray, DeclipReport]:
    """Declip (frames, channels) full-scale samples. Returns new array + report.

    Output can exceed 0 dBFS: that is the point. Lower the gain afterwards.
    """
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    out = np.empty_like(data)
    report = DeclipReport()
    for c in range(data.shape[1]):
        out[:, c], info = declip_channel(data[:, c], settings, peak=None if peaks is None else peaks[c])
        report.clip_level.append(info["clip_level"])
        report.clipped_fraction.append(info["clipped_fraction"])
        report.runs.append(info["runs"])
        report.longest_run.append(info["longest_run"])
        report.skipped_runs.append(info["skipped_runs"])
        report.peak_after.append(float(np.max(np.abs(out[:, c]))) if out.size else 0.0)
    return out, report
