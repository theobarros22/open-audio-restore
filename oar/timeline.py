"""Timeline and audio metadata models for open-audio-restore."""
from __future__ import annotations

from dataclasses import dataclass
import math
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


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _validate_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")


@dataclass(frozen=True)
class FrequencyBand:
    """Half-open or closed frequency interval [low_hz, high_hz] in Hertz."""

    low_hz: float
    high_hz: float

    def __post_init__(self) -> None:
        for name, value in (("low_hz", self.low_hz), ("high_hz", self.high_hz)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"FrequencyBand.{name} must be a real number.")
            if math.isnan(value) or math.isinf(value):
                raise ValueError(f"FrequencyBand.{name} must be finite.")
        if not (0.0 <= self.low_hz < self.high_hz):
            raise ValueError("FrequencyBand requires 0.0 <= low_hz < high_hz.")

    def validate_for(self, rate_hz: int) -> None:
        _validate_positive_int(rate_hz, "rate_hz")
        nyquist = rate_hz / 2.0
        if self.high_hz > nyquist:
            raise ValueError(
                f"FrequencyBand high_hz ({self.high_hz}) exceeds Nyquist ({nyquist})."
            )


def seconds_to_frame(
    seconds: float,
    rate_hz: int,
    total_frames: int | None = None,
) -> int:
    """Convert a finite timestamp in seconds to the nearest frame index, clamped to [0, total_frames]."""
    _validate_positive_int(rate_hz, "rate_hz")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError("seconds must be a real number.")
    if math.isnan(seconds) or math.isinf(seconds):
        raise ValueError("seconds must be finite.")
    frame = max(0, int(round(seconds * rate_hz)))
    if total_frames is not None:
        _validate_non_negative_int(total_frames, "total_frames")
        frame = min(frame, total_frames)
    return frame


def frame_to_seconds(frame: int, rate_hz: int) -> float:
    """Convert a non-negative frame index to seconds."""
    _validate_non_negative_int(frame, "frame")
    _validate_positive_int(rate_hz, "rate_hz")
    return frame / rate_hz
