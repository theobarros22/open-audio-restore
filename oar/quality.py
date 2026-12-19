"""Objective quality report: measures a render and flags the usual failures.

Born from the "SHOW CAMPO SB" listening test, where every processed version
was rejected. Measured afterwards, they all had the same problems: loudness
range squashed to 1.4-3.5 LU (the desk feed had 15 LU) and 12-17 dB more
energy below 120 Hz than the source; the source itself was a
polarity-inverted mono feed clipped on 6 % of its samples. This module puts
numbers on those problems so a render is checked before anyone listens.

All inputs are float64 full-scale samples, shape (frames, channels).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from oar.mastering.loudness import measure_samples
from oar.restoration.stereo import MONO_INVERTED, PHASE_PROBLEM, analyze_stereo

BANDS_HZ = ((20, 120), (120, 350), (350, 1000), (1000, 3000), (3000, 6000), (6000, 12000), (12000, 20000))
BAND_NAMES = ("sub/grave", "corpo", "médio", "presença", "brilho", "agudo", "ar")


@dataclass
class QualityReport:
    rate_hz: int
    channels: int
    duration_s: float
    integrated_lufs: float
    loudness_range_lu: float
    true_peak_dbtp: float
    clipped_fraction: float
    correlation: float
    stereo_verdict: str
    dynamics_p10_p90_db: float
    bands_db: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        def r(v):
            return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(v, 2)
        return {
            "rate_hz": self.rate_hz, "channels": self.channels, "duration_s": r(self.duration_s),
            "integrated_lufs": r(self.integrated_lufs), "loudness_range_lu": r(self.loudness_range_lu),
            "true_peak_dbtp": r(self.true_peak_dbtp), "clipped_percent": r(100 * self.clipped_fraction),
            "correlation": r(self.correlation), "stereo_verdict": self.stereo_verdict,
            "dynamics_p10_p90_db": r(self.dynamics_p10_p90_db),
            "bands_db": {k: r(v) for k, v in self.bands_db.items()},
        }


def clipped_fraction(samples: np.ndarray, min_run: int = 3) -> float:
    """Fraction of samples sitting on a flat run at the file's peak (>= min_run long)."""
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    total = 0
    for c in range(data.shape[1]):
        x = np.abs(data[:, c])
        peak = x.max() if x.size else 0.0
        if peak <= 0:
            continue
        mask = x >= peak * 0.999
        d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        total += int(np.sum(np.where(ends - starts >= min_run, ends - starts, 0)))
    return total / data.size if data.size else 0.0


def band_balance(samples: np.ndarray, rate_hz: int, nfft: int = 8192) -> dict[str, float]:
    """Energy per band in dB relative to the 20 Hz-20 kHz total (long-term spectrum).

    Channel powers are averaged (never the samples): averaging the samples of
    a polarity-inverted pair would measure only their tiny difference.
    """
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.shape[0] < nfft:
        data = np.pad(data, ((0, nfft - data.shape[0]), (0, 0)))
    frames = data.shape[0] // nfft
    power = 0.0
    for c in range(data.shape[1]):
        seg = data[: frames * nfft, c].reshape(frames, nfft) * np.hanning(nfft)
        power = power + (np.abs(np.fft.rfft(seg, axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(nfft, 1.0 / rate_hz)
    total = power[(freqs >= 20) & (freqs < min(20000, rate_hz / 2))].sum()
    out = {}
    for name, (lo, hi) in zip(BAND_NAMES, BANDS_HZ):
        sel = (freqs >= lo) & (freqs < min(hi, rate_hz / 2))
        e = power[sel].sum()
        out[name] = 10 * math.log10(e / total) if total > 0 and e > 0 else -math.inf
    return out


def _dynamics(samples: np.ndarray, rate_hz: int) -> float:
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    w = int(0.4 * rate_hz)
    n = data.shape[0] // w
    if n < 5:
        return 0.0
    # mean power over channels, so an inverted pair is not measured as silence
    rms = np.sqrt((data[: n * w] ** 2).mean(axis=1).reshape(n, w).mean(axis=1) + 1e-20)
    db = 20 * np.log10(rms)
    db = db[db > db.max() - 60]  # ignore digital silence
    return float(np.percentile(db, 90) - np.percentile(db, 10))


def analyze(samples: np.ndarray, rate_hz: int) -> QualityReport:
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    loud = measure_samples(data[:, :2], rate_hz)
    stereo = analyze_stereo(data)
    return QualityReport(
        rate_hz=rate_hz, channels=data.shape[1], duration_s=data.shape[0] / rate_hz,
        integrated_lufs=loud.integrated_lufs, loudness_range_lu=loud.loudness_range_lu,
        true_peak_dbtp=loud.true_peak_dbtp, clipped_fraction=clipped_fraction(data),
        correlation=stereo.correlation, stereo_verdict=stereo.verdict,
        dynamics_p10_p90_db=_dynamics(data, rate_hz), bands_db=band_balance(data, rate_hz))


@dataclass(frozen=True)
class Finding:
    severity: str  # "erro" | "aviso"
    code: str
    message: str


@dataclass
class Limits:
    ceiling_dbtp: float = -1.0
    max_clipped_fraction: float = 0.0005
    min_lra_lu: float = 4.0            # live music / speech with life in it
    max_lra_drop_ratio: float = 0.5    # keep at least half the source's LRA
    max_treble_loss_db: float = 4.0    # brilho+agudo+ar vs source
    max_low_gain_db: float = 4.0       # sub/grave vs source


def check(report: QualityReport, source: QualityReport | None = None, limits: Limits | None = None
          ) -> list[Finding]:
    """Flag problems in ``report``; with ``source`` also compare before/after."""
    lim = limits or Limits()
    out: list[Finding] = []
    if report.stereo_verdict == MONO_INVERTED:
        out.append(Finding("erro", "polaridade", "Canal invertido: em mono (celular/TV) o áudio quase some."))
    elif report.stereo_verdict == PHASE_PROBLEM:
        out.append(Finding("aviso", "fase", f"Correlação {report.correlation:.2f}: risco de cancelamento em mono."))
    if report.clipped_fraction > lim.max_clipped_fraction:
        out.append(Finding("erro", "clipagem", f"{100 * report.clipped_fraction:.2f}% das amostras clipadas."))
    if math.isfinite(report.true_peak_dbtp) and report.true_peak_dbtp > lim.ceiling_dbtp + 0.05:
        out.append(Finding("erro", "true_peak", f"True peak {report.true_peak_dbtp:.1f} dBTP acima de {lim.ceiling_dbtp:.1f}."))
    if source is None:
        if report.loudness_range_lu < lim.min_lra_lu:
            out.append(Finding("aviso", "dinamica", f"LRA {report.loudness_range_lu:.1f} LU: som achatado."))
        return out
    src_lra = source.loudness_range_lu
    if src_lra >= lim.min_lra_lu and report.loudness_range_lu < max(lim.min_lra_lu * 0.75, src_lra * lim.max_lra_drop_ratio):
        out.append(Finding("erro", "sobrecompressao",
                           f"LRA caiu de {src_lra:.1f} para {report.loudness_range_lu:.1f} LU: dinâmica esmagada."))

    def energy(rep, names):
        return 10 * math.log10(sum(10 ** (rep.bands_db[n] / 10) for n in names if math.isfinite(rep.bands_db[n])) + 1e-30)
    gain = report.bands_db["sub/grave"] - source.bands_db["sub/grave"]
    if gain > lim.max_low_gain_db:
        out.append(Finding("erro" if gain > 2 * lim.max_low_gain_db else "aviso", "embolado",
                           f"Graves (<120 Hz) {gain:+.1f} dB vs fonte: risco de embolar."))
    if source.clipped_fraction > 0.005:
        # Hard clipping adds harmonics above 1 kHz, so a clipped source's
        # treble is partly distortion and not a fair reference for "muffled".
        out.append(Finding("aviso", "fonte_clipada",
                           "Fonte clipada: comparação de agudos pulada (parte deles é distorção)."))
        return out
    treble = ("brilho", "agudo", "ar")
    loss = energy(source, treble) - energy(report, treble)
    if loss > lim.max_treble_loss_db:
        out.append(Finding("erro", "abafado", f"Agudos (3-20 kHz) {loss:.1f} dB abaixo da fonte: som abafado."))
    pres = report.bands_db["presença"] - source.bands_db["presença"]
    if pres < -3.0:
        out.append(Finding("aviso", "voz_recuada", f"Presença (1-3 kHz) {pres:+.1f} dB vs fonte: voz perde inteligibilidade."))
    return out
