"""Timeline and audio metadata models for open-audio-restore."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any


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


def _validate_non_empty_id(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _validate_label(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")
    return value


def _validate_channels_tuple(channels: object, name: str = "channels") -> None:
    if channels is None:
        return
    if not isinstance(channels, tuple):
        raise ValueError(f"{name} must be a tuple of non-negative integers or None.")
    if len(channels) == 0:
        raise ValueError(f"{name} must be non-empty when specified.")
    seen: set[int] = set()
    for ch in channels:
        _validate_non_negative_int(ch, name)
        if ch in seen:
            raise ValueError(f"{name} must not contain duplicate indices.")
        seen.add(ch)


@dataclass(frozen=True)
class Marker:
    """Named point-in-time marker at an exact sample frame."""

    id: str
    frame: int
    label: str = ""

    def __post_init__(self) -> None:
        _validate_non_empty_id(self.id, "Marker.id")
        _validate_non_negative_int(self.frame, "Marker.frame")
        _validate_label(self.label, "Marker.label")

    def validate_for(self, total_frames: int) -> None:
        _validate_non_negative_int(total_frames, "total_frames")
        if not (0 <= self.frame <= total_frames):
            raise ValueError(
                f"Marker frame ({self.frame}) exceeds total_frames ({total_frames})."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "frame": self.frame,
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: object) -> Marker:
        if not isinstance(data, Mapping):
            raise ValueError("Marker data must be a dictionary.")
        if "id" not in data:
            raise ValueError("Marker requires 'id'.")
        if "frame" not in data:
            raise ValueError("Marker requires 'frame'.")
        return cls(
            id=data["id"],
            frame=data["frame"],
            label=data.get("label", ""),
        )


@dataclass(frozen=True)
class Region:
    """Named non-empty half-open sample region [start_frame, end_frame) with optional channels."""

    id: str
    start_frame: int
    end_frame: int
    label: str = ""
    channels: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_id(self.id, "Region.id")
        _validate_non_negative_int(self.start_frame, "Region.start_frame")
        _validate_non_negative_int(self.end_frame, "Region.end_frame")
        if not (0 <= self.start_frame < self.end_frame):
            raise ValueError("Region requires 0 <= start_frame < end_frame (non-empty).")
        _validate_label(self.label, "Region.label")
        _validate_channels_tuple(self.channels, "Region.channels")

    @property
    def span(self) -> SampleSpan:
        return SampleSpan(self.start_frame, self.end_frame)

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame

    def validate_for(
        self,
        total_frames: int,
        total_channels: int | None = None,
    ) -> None:
        _validate_non_negative_int(total_frames, "total_frames")
        if self.end_frame > total_frames:
            raise ValueError(
                f"Region end_frame ({self.end_frame}) exceeds total_frames ({total_frames})."
            )
        if total_channels is not None:
            _validate_non_negative_int(total_channels, "total_channels")
            if self.channels is not None:
                for ch in self.channels:
                    if ch >= total_channels:
                        raise ValueError(
                            f"Region channel {ch} out of range for {total_channels} channel(s)."
                        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "label": self.label,
            "channels": list(self.channels) if self.channels is not None else None,
        }

    @classmethod
    def from_dict(cls, data: object) -> Region:
        if not isinstance(data, Mapping):
            raise ValueError("Region data must be a dictionary.")
        if "id" not in data:
            raise ValueError("Region requires 'id'.")
        if "start_frame" not in data:
            raise ValueError("Region requires 'start_frame'.")
        if "end_frame" not in data:
            raise ValueError("Region requires 'end_frame'.")

        raw_channels = data.get("channels", None)
        if raw_channels is None:
            channels: tuple[int, ...] | None = None
        elif isinstance(raw_channels, (list, tuple)):
            channels = tuple(raw_channels)
        else:
            raise ValueError("Region.channels must be a list of integers or None.")

        return cls(
            id=data["id"],
            start_frame=data["start_frame"],
            end_frame=data["end_frame"],
            label=data.get("label", ""),
            channels=channels,
        )
