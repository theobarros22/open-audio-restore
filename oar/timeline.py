"""Timeline and audio metadata models for open-audio-restore."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioInfo:
    """Validated metadata for a 16-bit PCM WAV file."""

    path: Path
    rate_hz: int
    channels: int
    frames: int
    sample_width: int = 2

    @property
    def duration_s(self) -> float:
        return self.frames / self.rate_hz

    @property
    def channel_names(self) -> tuple[str, ...]:
        return ("mono",) if self.channels == 1 else ("L", "R")


@dataclass(frozen=True)
class SampleSpan:
    """Half-open frame interval [start_frame, end_frame)."""

    start_frame: int
    end_frame: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.start_frame, bool)
            or not isinstance(self.start_frame, int)
            or isinstance(self.end_frame, bool)
            or not isinstance(self.end_frame, int)
        ):
            raise ValueError("SampleSpan frame bounds must be integers.")
        if not 0 <= self.start_frame <= self.end_frame:
            raise ValueError("SampleSpan requires 0 <= start_frame <= end_frame.")

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame

    def validate_for(self, total_frames: int) -> None:
        if isinstance(total_frames, bool) or not isinstance(total_frames, int) or total_frames < 0:
            raise ValueError("total_frames must be a non-negative integer.")
        if self.end_frame > total_frames:
            raise ValueError("SampleSpan exceeds audio length.")
