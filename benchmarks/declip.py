"""Declip benchmark with a ground truth: clip a clean recording, rebuild, score.

    python -m benchmarks.declip                       # synthetic signal (CI)
    python -m benchmarks.declip voz.wav show.wav      # your own clean files

SDR (signal-to-distortion ratio, dB) against the unclipped original: higher is
better. "baseline" is the cubic-spline repair used by the v3-v6 show scripts
(needs scipy; skipped without it). Results of 19/12/2026 on the SHOW CAMPO SB
camera audio are in docs/restauracao-declip.md.
"""
from __future__ import annotations

import sys
import time
import wave

import numpy as np

from oar.restoration.declip import declip

FRACTIONS = (0.0, 0.01, 0.03, 0.065, 0.10)


def sdr(ref, est):
    err = np.sum((ref - est) ** 2)
    return float("inf") if err == 0 else 10 * np.log10(np.sum(ref ** 2) / err)


def load(path, seconds=20.0):
    with wave.open(path, "rb") as w:
        width, ch, rate = w.getsampwidth(), w.getnchannels(), w.getframerate()
        raw = w.readframes(min(w.getnframes(), int(seconds * rate)))
    if width == 2:
        x = np.frombuffer(raw, "<i2") / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, "<f4").astype(float) if w.getcomptype() == "NONE" else None
    else:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v) / float(1 << 23)
    x = x.reshape(-1, ch).mean(axis=1)
    return x / np.max(np.abs(x)) * 0.99, rate


def synthetic(rate=44100, seconds=10.0):
    rng = np.random.default_rng(0)
    t = np.arange(int(rate * seconds)) / rate
    x = sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))
            for f, a in ((98, 1), (196, .7), (247, .5), (294, .5), (587, .3), (1175, .2), (2349, .1)))
    x = x * (0.4 + 0.6 * np.sin(2 * np.pi * 0.3 * t) ** 2) + 0.01 * rng.standard_normal(len(t))
    return x / np.max(np.abs(x)) * 0.99, rate


def baseline_spline(y, rate):
    """Faithful port of declip_deep() from the v3-v6 show scripts (dsp_remaster_v3.py)."""
    from scipy.interpolate import CubicSpline
    x = y.astype(np.float64).copy()
    n, win = len(x), rate // 2
    nw = int(np.ceil(n / win))
    env = np.repeat(np.maximum(np.pad(np.abs(x), (0, nw * win - n)).reshape(nw, win).max(1), 0.15), win)[:n]
    dx = np.abs(np.diff(x, prepend=x[0]))
    bad = (np.abs(x) >= 0.958 * env) | ((np.abs(x) >= 0.865 * env) & (dx <= 0.012 * env))
    d = np.diff(np.concatenate([[0], bad.astype(np.int8), [0]]))
    groups = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if b - a < 2:
            continue
        if groups and a <= groups[-1][1] + 5:
            groups[-1] = (groups[-1][0], b)
        else:
            groups.append((a, b))
    for a, b in groups:
        if b - a > 140:
            continue
        idx = np.arange(max(0, a - 10), min(n, b + 10))
        m = (idx >= max(0, a - 1)) & (idx < min(n, b + 1))
        good, miss = idx[~m], idx[m]
        if len(good) < 6:
            continue
        rec = np.clip(CubicSpline(good, x[good], bc_type="natural")(miss), -1.65 * env[a], 1.65 * env[a])
        x[miss] = np.where(np.sign(x[miss]) * rec >= np.abs(x[miss]) * 0.96, rec, x[miss])
    return x


def run(name, x, rate):
    try:
        import scipy  # noqa: F401
        has_baseline = True
    except ImportError:
        has_baseline = False
    print(f"\n== {name} ({rate} Hz, {len(x) / rate:.0f} s)")
    print(f"{'clip %':>7} | {'clipado':>8} {'baseline':>9} {'novo':>7} | {'ganho novo':>10} | RTF")
    for fraction in FRACTIONS:
        level = 1.0 if fraction == 0 else np.quantile(np.abs(x), 1 - fraction)
        y = np.clip(x, -level, level)
        t0 = time.perf_counter()
        z = declip(y[:, None])[0][:, 0]
        rtf = (time.perf_counter() - t0) / (len(x) / rate)
        base = sdr(x, baseline_spline(y, rate)) if has_baseline else float("nan")
        a, c = sdr(x, y), sdr(x, z)
        gain = "    (igual)" if fraction == 0 and c == float("inf") else f"{c - a:+10.1f}"
        print(f"{100 * fraction:7.1f} | {a:8.1f} {base:9.1f} {c:7.1f} | {gain} | {rtf:.3f}")


def main(argv):
    if not argv:
        run("sintético", *synthetic())
    for path in argv:
        run(path, *load(path))


if __name__ == "__main__":
    main(sys.argv[1:])
