"""Streaming PCM16 WAV diagnostics for antiphase, clipping, and level analysis."""
from __future__ import annotations

from array import array
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

from oar.audio_io import DEFAULT_BLOCK_FRAMES, probe, read_blocks


@dataclass(frozen=True)
class AudioDiagnostic:
    """Summary of level, clipping, and L/R phase correlation for a PCM16 WAV."""

    path: Path
    rate_hz: int
    channels: int
    frames: int
    duration_s: float
    peak_dbfs: tuple[float, ...]
    rms_dbfs: tuple[float, ...]
    clipped_samples: tuple[int, ...]
    clip_events: tuple[int, ...]
    lr_correlation: float
    antiphase_detected: bool
    recommended_channel: int | None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "rate_hz": self.rate_hz,
            "channels": self.channels,
            "frames": self.frames,
            "duration_s": round(self.duration_s, 4),
            "peak_dbfs": [round(v, 2) for v in self.peak_dbfs],
            "rms_dbfs": [round(v, 2) for v in self.rms_dbfs],
            "clipped_samples": list(self.clipped_samples),
            "clip_events": list(self.clip_events),
            "lr_correlation": round(self.lr_correlation, 4),
            "antiphase_detected": self.antiphase_detected,
            "recommended_channel": self.recommended_channel,
            "warnings": list(self.warnings),
        }


def _dbfs(linear_amplitude: float) -> float:
    return 20.0 * math.log10(max(1e-9, linear_amplitude / 32768.0))


def diagnose_wav(
    path: Path | str,
    *,
    block_frames: int = DEFAULT_BLOCK_FRAMES,
    clip_threshold: int = 32600,
) -> AudioDiagnostic:
    """Analyze a mono or stereo 16-bit PCM WAV in bounded blocks."""
    if isinstance(clip_threshold, bool) or not isinstance(clip_threshold, int) or not 1 <= clip_threshold <= 32768:
        raise ValueError("clip_threshold must be an integer between 1 and 32768.")

    info = probe(path)
    ch = info.channels
    peak = [0] * ch
    sum_sq = [0.0] * ch
    clipped = [0] * ch
    clip_events = [0] * ch
    in_clip = [False] * ch
    sum_lr = 0.0
    total_frames = 0

    for block in read_blocks(info.path, block_frames=block_frames):
        samples = array("h")
        samples.frombytes(block.pcm16)
        if sys.byteorder != "little":
            samples.byteswap()
        total_frames += block.frames

        for c in range(ch):
            cs = samples[c::ch]
            lo = min(cs)
            hi = max(cs)
            blk_peak = max(-lo if lo < 0 else lo, -hi if hi < 0 else hi)
            if blk_peak > peak[c]:
                peak[c] = blk_peak
            sum_sq[c] += sum(v * v for v in cs)
            if blk_peak >= clip_threshold:
                prev = in_clip[c]
                for v in cs:
                    av = -v if v < 0 else v
                    if av >= clip_threshold:
                        clipped[c] += 1
                        if not prev:
                            clip_events[c] += 1
                            prev = True
                    else:
                        prev = False
                in_clip[c] = prev
            else:
                in_clip[c] = False

        if ch == 2:
            sum_lr += sum(a * b for a, b in zip(samples[0::2], samples[1::2]))

    peak_dbfs = tuple(_dbfs(float(p)) for p in peak)
    rms_dbfs = tuple(
        _dbfs(math.sqrt(sum_sq[c] / max(1, total_frames))) for c in range(ch)
    )
    if ch == 2:
        denom = math.sqrt(sum_sq[0] * sum_sq[1])
        lr_corr = sum_lr / denom if denom > 0.0 else 0.0
    else:
        lr_corr = 1.0

    antiphase = ch == 2 and lr_corr <= -0.85
    recommended: int | None = None
    warnings: list[str] = []

    if antiphase:
        recommended = 0 if clipped[0] <= clipped[1] else 1
        warnings.append(
            f"Strong L/R antiphase detected (correlation {lr_corr:.4f}); "
            f"mono playback will cancel audio. Channel {recommended} has fewer clipped samples."
        )
    if any(c > 0 for c in clipped):
        warnings.append(
            f"Clipping detected ({sum(clipped)} clipped samples across {sum(clip_events)} events). "
            "Run float32 de-clipping before applying attenuation."
        )

    return AudioDiagnostic(
        path=info.path,
        rate_hz=info.rate_hz,
        channels=ch,
        frames=total_frames,
        duration_s=total_frames / info.rate_hz,
        peak_dbfs=peak_dbfs,
        rms_dbfs=rms_dbfs,
        clipped_samples=tuple(clipped),
        clip_events=tuple(clip_events),
        lr_correlation=lr_corr,
        antiphase_detected=antiphase,
        recommended_channel=recommended,
        warnings=tuple(warnings),
    )
