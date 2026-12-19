"""Stereo sanity: catch a mono source recorded with one channel inverted.

Live desks often send the same mono bus to both recorder inputs with one leg
reversed. Played on speakers it sounds hollow and wide; summed to mono (phone,
TV, YouTube on a mono device) the music almost disappears. Every mix decision
taken on such a file is wrong, so this check runs first.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STEREO = "stereo"
MONO = "dual_mono"
MONO_INVERTED = "mono_inverted"
PHASE_PROBLEM = "phase_problem"


@dataclass(frozen=True)
class StereoReport:
    channels: int
    correlation: float
    side_to_mid_db: float
    verdict: str

    def to_dict(self) -> dict:
        return {"channels": self.channels, "correlation": round(self.correlation, 4),
                "side_to_mid_db": round(self.side_to_mid_db, 2), "verdict": self.verdict}


def _db(v: float) -> float:
    return 20.0 * np.log10(max(v, 1e-12))


def analyze_stereo(samples: np.ndarray) -> StereoReport:
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1 or data.shape[1] == 1:
        return StereoReport(1, 1.0, -np.inf, MONO)
    left, right = data[:, 0], data[:, 1]
    sl, sr = np.std(left), np.std(right)
    corr = float(np.dot(left - left.mean(), right - right.mean()) / (len(left) * sl * sr)) if sl > 0 and sr > 0 else 0.0
    mid, side = (left + right) / 2, (left - right) / 2
    s2m = _db(float(np.std(side))) - _db(float(np.std(mid)))
    if corr <= -0.9:
        verdict = MONO_INVERTED
    elif corr < -0.2:
        verdict = PHASE_PROBLEM
    elif corr >= 0.98:
        verdict = MONO
    else:
        verdict = STEREO
    return StereoReport(2, corr, s2m, verdict)


def fix_polarity(samples: np.ndarray, report: StereoReport | None = None, *, fold_to_mono: bool = True
                 ) -> tuple[np.ndarray, bool]:
    """Undo an inverted channel. Returns (new samples, changed?).

    With ``fold_to_mono`` a mono-inverted source becomes true dual mono
    (L - R) / 2 on both channels, which also averages out the small
    differences between the two recorder inputs.
    """
    data = np.asarray(samples, dtype=np.float64)
    report = report or analyze_stereo(data)
    if report.verdict != MONO_INVERTED:
        return data.copy(), False
    if fold_to_mono:
        mono = (data[:, 0] - data[:, 1]) / 2.0
        return np.stack([mono, mono], axis=1), True
    out = data.copy()
    out[:, 1] = -out[:, 1]
    return out, True
