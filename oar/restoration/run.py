"""File-level restoration: polarity fix + declip, in bounded memory."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

import numpy as np

from oar.audio_io import probe, read_blocks
from oar.dsp import pcm_block, quantize_pcm
from oar.mastering import FULL_SCALE_16
from oar.render import write_wav_atomic
from oar.restoration.declip import DeclipSettings, clip_mask, declip, declip_masked
from oar.restoration.stereo import MONO_INVERTED, StereoReport, _db

CHUNK = 1 << 18          # frames processed per step
CONTEXT = 4096           # frames of overlap on each side (2 declip blocks)


@dataclass
class RestoreResult:
    output: Path
    sha256: str
    frames: int
    rate_hz: int
    stereo: StereoReport
    polarity_fixed: bool
    headroom_db: float
    clipped_fraction: list[float] = field(default_factory=list)
    runs: list[int] = field(default_factory=list)
    longest_run: list[int] = field(default_factory=list)
    elapsed_s: float = 0.0
    inverted_gain: float | None = None
    both_clipped_fraction: float | None = None

    def to_dict(self) -> dict:
        return {"output": str(self.output), "sha256": self.sha256, "frames": self.frames,
                "rate_hz": self.rate_hz, "stereo": self.stereo.to_dict(),
                "polarity_fixed": self.polarity_fixed, "headroom_db": self.headroom_db,
                "clipped_percent": [round(100 * v, 3) for v in self.clipped_fraction],
                "runs": self.runs, "longest_run": self.longest_run,
                "inverted_gain": None if self.inverted_gain is None else round(self.inverted_gain, 4),
                "both_clipped_percent": (None if self.both_clipped_fraction is None
                                         else round(100 * self.both_clipped_fraction, 3)),
                "elapsed_s": round(self.elapsed_s, 2),
                "rtf": round(self.elapsed_s / (self.frames / self.rate_hz), 4) if self.frames else None}


def _read_all_blocks(path):
    info = probe(path)
    for block in read_blocks(path, block_frames=CHUNK):
        yield pcm_block(block.raw, info.channels, info.sample_width) / FULL_SCALE_16


def _scan(path, channels):
    peaks = np.zeros(channels)
    sums = np.zeros((2, 2))
    acc = np.zeros(channels)
    n = 0
    for x in _read_all_blocks(path):
        peaks = np.maximum(peaks, np.abs(x).max(axis=0))
        if channels == 2:
            sums += x.T @ x
            acc += x.sum(axis=0)
        n += x.shape[0]
    if channels == 2 and n:
        cov = sums / n - np.outer(acc / n, acc / n)
        sl, sr = np.sqrt(max(cov[0, 0], 0)), np.sqrt(max(cov[1, 1], 0))
        corr = float(cov[0, 1] / (sl * sr)) if sl > 0 and sr > 0 else 0.0
        mid = 0.25 * (sums[0, 0] + sums[1, 1] + 2 * sums[0, 1]) / n
        side = 0.25 * (sums[0, 0] + sums[1, 1] - 2 * sums[0, 1]) / n
        s2m = _db(np.sqrt(side)) - _db(np.sqrt(mid))
        verdict = ("mono_inverted" if corr <= -0.9 else "phase_problem" if corr < -0.2
                   else "dual_mono" if corr >= 0.98 else "stereo")
        stereo = StereoReport(2, corr, s2m, verdict)
    else:
        stereo = StereoReport(channels, 1.0, -np.inf, "dual_mono")
    return peaks, stereo, n


def _inverted_gain(path, levels) -> float:
    """g in R = -g * L, fitted on samples where neither channel is clipped."""
    lr = ll = 0.0
    for x in _read_all_blocks(path):
        ok = (np.abs(x[:, 0]) < levels[0]) & (np.abs(x[:, 1]) < levels[1])
        lr += float(np.dot(x[ok, 0], x[ok, 1]))
        ll += float(np.dot(x[ok, 0], x[ok, 0]))
    return -lr / ll if ll > 0 else 1.0


def fold_inverted(ext: np.ndarray, levels, g: float, settings: DeclipSettings
                  ) -> tuple[np.ndarray, np.ndarray, float]:
    """Mono estimate from an inverted pair, in left-channel units.

    Where only one channel clipped, the other one still holds the true
    waveform, so it is used directly; only samples clipped on *both*
    channels are left for the declipper, with the higher of the two limits.
    """
    left, right = ext[:, 0], -ext[:, 1] / g
    cl = np.abs(ext[:, 0]) >= levels[0]
    cr = np.abs(ext[:, 1]) >= levels[1]
    mono = np.where(cl & ~cr, right, np.where(cr & ~cl, left, (left + right) / 2))
    both = cl & cr
    mono = np.where(both, left, mono)
    level = max(levels[0], levels[1] / g)
    return mono, both, level


def restore_file(source: Path | str, dest: Path | str, *, declip_on: bool = True,
                 fix_polarity: bool = True, headroom_db: float = -12.0,
                 settings: DeclipSettings | None = None, sample_width: int = 3) -> RestoreResult:
    """Write a restored copy of ``source``. Never touches the source.

    Output is lowered by ``headroom_db`` (default -12 dB) so rebuilt peaks,
    which can rise up to +12 dB over the old clip level, fit without clipping.
    Use 24-bit output (default) so the lowered level costs no resolution.
    """
    t0 = time.perf_counter()
    settings = settings or DeclipSettings()
    info = probe(source)
    ch = info.channels
    peaks, stereo, frames = _scan(source, ch)
    flip = fix_polarity and stereo.verdict == MONO_INVERTED
    levels = [settings.threshold * p for p in peaks]
    g = _inverted_gain(source, levels) if flip else 1.0
    mono_runs = [0, 0]
    gain = 10 ** (headroom_db / 20)
    clipped = np.zeros(ch)
    runs = np.zeros(ch, int)
    longest = np.zeros(ch, int)

    def chunks():
        prev = np.zeros((0, ch))
        pending = None
        for x in _read_all_blocks(source):
            pending = x if pending is None else np.concatenate([pending, x])
            while pending.shape[0] >= CHUNK + CONTEXT:
                core = pending[:CHUNK]
                ext = np.concatenate([prev[-CONTEXT:], core, pending[CHUNK:CHUNK + CONTEXT]])
                yield ext, min(CONTEXT, prev.shape[0]), CHUNK
                prev = core
                pending = pending[CHUNK:]
        if pending is not None and pending.shape[0]:
            ext = np.concatenate([prev[-CONTEXT:], pending])
            yield ext, min(CONTEXT, prev.shape[0]), pending.shape[0]

    def produce():
        for ext, before, count in chunks():
            if flip and declip_on:
                mono, both, level = fold_inverted(ext, levels, g, settings)
                fixed_m, info = declip_masked(mono, both, level, settings)
                core = ext[before:before + count]
                for c in range(ch):
                    clipped[c] += np.count_nonzero(np.abs(core[:, c]) >= levels[c])
                mono_runs[0] += np.count_nonzero(both[before:before + count])
                mono_runs[1] = max(mono_runs[1], info["longest_run"])
                runs[0] += info["runs"]
                longest[0] = max(longest[0], info["longest_run"])
                out = fixed_m[before:before + count]
                data, _ = quantize_pcm(np.stack([out, out], axis=1) * gain * FULL_SCALE_16, sample_width)
                yield data
                continue
            if declip_on:
                fixed, rep = declip(ext, settings, peaks=list(peaks))
                core = ext[before:before + count]
                for c in range(ch):
                    clipped[c] += np.count_nonzero(clip_mask(core[:, c], settings, peaks[c])[0])
                    runs[c] += rep.runs[c]
                    longest[c] = max(longest[c], rep.longest_run[c])
            else:
                fixed = ext
            out = fixed[before:before + count]
            if flip:
                mono = (out[:, 0] - out[:, 1]) / 2.0
                out = np.stack([mono, mono], axis=1)
            data, _ = quantize_pcm(out * gain * FULL_SCALE_16, sample_width)
            yield data

    sha = write_wav_atomic(dest, info.rate_hz, ch, produce(), sample_width=sample_width)
    result = RestoreResult(Path(dest), sha, frames, info.rate_hz, stereo, flip, headroom_db,
                           list(clipped / max(frames, 1)), runs.tolist(), longest.tolist(),
                           time.perf_counter() - t0)
    if flip:
        result.inverted_gain = g
        result.both_clipped_fraction = mono_runs[0] / max(frames, 1)
    return result
