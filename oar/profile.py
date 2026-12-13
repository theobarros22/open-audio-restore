"""Noise profile extraction, serialization, and legacy-compatible FFT primitives."""
from __future__ import annotations

import cmath
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
import math
from pathlib import Path

import numpy as np

from oar.audio_io import DEFAULT_BLOCK_FRAMES, probe, read_blocks
from oar.dsp import full_spectrum, hann as dsp_hann, pcm_block
from oar.spectral import SourceFingerprint, StftConfig
from oar.timeline import AudioInfo, SampleSpan

PROFILE_SCHEMA_VERSION = 1


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    return value


def _validate_power_of_two(fft_size: object, name: str = "fft_size") -> int:
    size = _validate_int(fft_size, name)
    if size < 2 or (size & (size - 1)) != 0:
        raise ValueError(f"{name} must be a power of 2 >= 2.")
    return size


@cache
def hann_window(fft_size: int) -> tuple[float, ...]:
    """Return the periodic Hann window matching legacy audio.py bit-for-bit."""
    size = _validate_power_of_two(fft_size)
    return tuple(0.5 - 0.5 * math.cos(math.tau * i / size) for i in range(size))


@cache
def _fft_tables(fft_size: int) -> tuple[tuple[int, ...], tuple[complex, ...]]:
    """Precompute bit-reversal order and twiddle roots for radix-2 Cooley-Tukey FFT."""
    size = _validate_power_of_two(fft_size)
    bits = size.bit_length() - 1
    order = tuple(int(f"{i:0{bits}b}"[::-1], 2) for i in range(size))
    roots = tuple(cmath.exp(-1j * math.tau * i / size) for i in range(size // 2))
    return order, roots


def fft_complex(values: Sequence[complex | float], fft_size: int) -> list[complex]:
    """Compute radix-2 Cooley-Tukey FFT matching legacy audio.py:fft bit-for-bit."""
    size = _validate_power_of_two(fft_size)
    if len(values) != size:
        raise ValueError(f"Expected {size} input values for FFT, got {len(values)}.")
    order, roots = _fft_tables(size)
    data = [complex(values[i]) for i in order]
    width = 2
    while width <= size:
        half = width // 2
        step = size // width
        for base in range(0, size, width):
            for i in range(half):
                a = base + i
                b = a + half
                odd = data[b] * roots[i * step]
                data[a], data[b] = data[a] + odd, data[a] - odd
        width *= 2
    return data


@dataclass(frozen=True)
class NoiseProfile:
    """Per-channel mean power spectrum captured from a noise-only audio span."""

    schema_version: int
    profile_id: str
    span: SampleSpan
    rate_hz: int
    channels: int
    channel_names: tuple[str, ...]
    fft_size: int
    hop_size: int
    window: str
    power_bins: tuple[tuple[float, ...], ...]
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        version = _validate_int(self.schema_version, "schema_version")
        if version != PROFILE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported noise profile schema_version {version}; expected {PROFILE_SCHEMA_VERSION}."
            )
        if not isinstance(self.profile_id, str) or not self.profile_id:
            raise ValueError("profile_id must be a non-empty string.")
        if not isinstance(self.span, SampleSpan):
            raise ValueError("span must be a SampleSpan.")
        rate_hz = _validate_int(self.rate_hz, "rate_hz")
        if rate_hz <= 0:
            raise ValueError("rate_hz must be a positive integer.")
        channels = _validate_int(self.channels, "channels")
        if channels not in (1, 2):
            raise ValueError("channels must be 1 or 2.")
        if (
            not isinstance(self.channel_names, tuple)
            or len(self.channel_names) != channels
            or any(not isinstance(name, str) or not name for name in self.channel_names)
        ):
            raise ValueError("channel_names must be a tuple of non-empty strings matching channels.")
        fft_size = _validate_power_of_two(self.fft_size)
        hop_size = _validate_int(self.hop_size, "hop_size")
        if not 0 < hop_size <= fft_size:
            raise ValueError("hop_size must satisfy 0 < hop_size <= fft_size.")
        if self.window != "hann":
            raise ValueError("Only the 'hann' window is supported.")
        if not isinstance(self.power_bins, tuple) or len(self.power_bins) != channels:
            raise ValueError("power_bins must contain one tuple per channel.")
        for ch_idx, ch_bins in enumerate(self.power_bins):
            if not isinstance(ch_bins, tuple) or len(ch_bins) != fft_size:
                raise ValueError(
                    f"power_bins[{ch_idx}] must be a tuple of length {fft_size}."
                )
            for value in ch_bins:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0.0
                ):
                    raise ValueError(
                        f"power_bins[{ch_idx}] values must be finite non-negative numbers."
                    )
        if not isinstance(self.warnings, tuple) or any(
            not isinstance(item, str) for item in self.warnings
        ):
            raise ValueError("warnings must be a tuple of strings.")

    def validate_compatible(
        self,
        info: AudioInfo,
        config: StftConfig | None = None,
    ) -> None:
        """Raise ValueError if this profile does not match the audio or STFT settings."""
        mismatches: list[str] = []
        if self.rate_hz != info.rate_hz:
            mismatches.append(f"rate_hz {self.rate_hz} != {info.rate_hz}")
        if self.channels != info.channels:
            mismatches.append(f"channels {self.channels} != {info.channels}")
        if config is not None:
            if self.fft_size != config.fft_size:
                mismatches.append(f"fft_size {self.fft_size} != {config.fft_size}")
            if self.hop_size != config.hop_size:
                mismatches.append(f"hop_size {self.hop_size} != {config.hop_size}")
            if self.window != config.window:
                mismatches.append(f"window {self.window!r} != {config.window!r}")
        if mismatches:
            details = "; ".join(mismatches)
            raise ValueError(
                f"Noise profile '{self.profile_id}' is incompatible with the current audio "
                f"({details}). Please recapture the noise profile on the current audio."
            )

    def to_dict(self) -> dict:
        """Serialize this noise profile to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "span": {
                "start_frame": self.span.start_frame,
                "end_frame": self.span.end_frame,
            },
            "rate_hz": self.rate_hz,
            "channels": self.channels,
            "channel_names": list(self.channel_names),
            "fft_size": self.fft_size,
            "hop_size": self.hop_size,
            "window": self.window,
            "power_bins": [list(channel_bins) for channel_bins in self.power_bins],
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict) -> NoiseProfile:
        """Validate and reconstruct a NoiseProfile from a dictionary."""
        if not isinstance(data, dict):
            raise ValueError("NoiseProfile data must be a dictionary.")
        schema_version = _validate_int(data.get("schema_version"), "schema_version")
        if schema_version != PROFILE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported noise profile schema_version {schema_version}; "
                f"expected {PROFILE_SCHEMA_VERSION}."
            )
        profile_id = data.get("profile_id")
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError("profile_id must be a non-empty string.")

        raw_span = data.get("span")
        if not isinstance(raw_span, dict):
            raise ValueError("span must be a dictionary.")
        span = SampleSpan(
            start_frame=_validate_int(raw_span.get("start_frame"), "span.start_frame"),
            end_frame=_validate_int(raw_span.get("end_frame"), "span.end_frame"),
        )

        rate_hz = _validate_int(data.get("rate_hz"), "rate_hz")
        channels = _validate_int(data.get("channels"), "channels")
        fft_size = _validate_power_of_two(data.get("fft_size"), "fft_size")
        hop_size = _validate_int(data.get("hop_size"), "hop_size")
        window = data.get("window")
        if not isinstance(window, str):
            raise ValueError("window must be a string.")

        raw_names = data.get("channel_names")
        if not isinstance(raw_names, (list, tuple)):
            raise ValueError("channel_names must be a list of strings.")
        channel_names = tuple(raw_names)

        raw_bins = data.get("power_bins")
        if not isinstance(raw_bins, (list, tuple)) or len(raw_bins) != channels:
            raise ValueError("power_bins must be a list with one entry per channel.")
        parsed_bins: list[tuple[float, ...]] = []
        for ch_idx, ch_values in enumerate(raw_bins):
            if not isinstance(ch_values, (list, tuple)) or len(ch_values) != fft_size:
                raise ValueError(
                    f"power_bins[{ch_idx}] must have length {fft_size}."
                )
            converted: list[float] = []
            for value in ch_values:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0.0
                ):
                    raise ValueError(
                        f"power_bins[{ch_idx}] values must be finite non-negative numbers."
                    )
                converted.append(float(value))
            parsed_bins.append(tuple(converted))

        raw_warnings = data.get("warnings", ())
        if not isinstance(raw_warnings, (list, tuple)) or any(
            not isinstance(item, str) for item in raw_warnings
        ):
            raise ValueError("warnings must be a list of strings.")

        return cls(
            schema_version=schema_version,
            profile_id=profile_id,
            span=span,
            rate_hz=rate_hz,
            channels=channels,
            channel_names=channel_names,
            fft_size=fft_size,
            hop_size=hop_size,
            window=window,
            power_bins=tuple(parsed_bins),
            warnings=tuple(raw_warnings),
        )


def _frame_powers(frames: np.ndarray, size: int) -> np.ndarray:
    """Power spectra |rfft(frame * hann)|^2 for each row of `frames` (positive bins)."""
    spectrum = np.fft.rfft(frames * dsp_hann(size), axis=1)
    return spectrum.real ** 2 + spectrum.imag ** 2


def learn_profile(
    path: Path | str,
    span: SampleSpan,
    config: StftConfig | None = None,
    *,
    profile_id: str = "profile-1",
    info: AudioInfo | None = None,
) -> NoiseProfile:
    """Learn a per-channel noise power profile from a bounded span of a WAV file."""
    cfg = StftConfig() if config is None else config
    audio_info = probe(path) if info is None else info
    span.validate_for(audio_info.frames)
    if span.frames < cfg.fft_size:
        raise ValueError(
            f"Noise profile needs at least {cfg.fft_size / audio_info.rate_hz:.3f} seconds."
        )

    fingerprint = SourceFingerprint.from_path(path)
    size, hop = cfg.fft_size, cfg.hop_size
    offset_count = (span.frames - size) // hop + 1
    half_sums = np.zeros((audio_info.channels, size // 2 + 1), dtype=np.float64)
    pending = np.zeros((0, audio_info.channels), dtype=np.float64)
    read_frames = 0
    processed = 0
    for block in read_blocks(path, span=span, block_frames=DEFAULT_BLOCK_FRAMES):
        if block.rate_hz != audio_info.rate_hz or block.channels != audio_info.channels:
            raise ValueError("Source WAV format changed while learning noise profile.")
        pending = np.concatenate([pending, pcm_block(block.raw, audio_info.channels, block.sample_width)])
        read_frames += block.frames
        available = (pending.shape[0] - size) // hop + 1 if pending.shape[0] >= size else 0
        available = min(available, offset_count - processed)
        if available <= 0:
            continue
        starts = np.arange(available) * hop
        for ch in range(audio_info.channels):
            frames = np.lib.stride_tricks.sliding_window_view(pending[:, ch], size)[starts]
            half_sums[ch] += _frame_powers(frames, size).sum(axis=0)
        processed += available
        pending = pending[available * hop:]

    if read_frames != span.frames or processed != offset_count:
        raise ValueError("Truncated WAV data while learning noise profile.")
    if SourceFingerprint.from_path(path) != fingerprint:
        raise ValueError("Source WAV changed while learning noise profile.")
    powers = [full_spectrum(half_sums[ch] / offset_count, size).tolist()
              for ch in range(audio_info.channels)]
    power_bins = [tuple(channel) for channel in powers]

    warnings: list[str] = []
    if span.frames < 4 * cfg.fft_size:
        warnings.append(
            f"Noise profile selection is short ({span.frames} frames; recommended at least "
            f"{4 * cfg.fft_size} frames) and may be less stable."
        )

    return NoiseProfile(
        schema_version=PROFILE_SCHEMA_VERSION,
        profile_id=profile_id,
        span=span,
        rate_hz=audio_info.rate_hz,
        channels=audio_info.channels,
        channel_names=audio_info.channel_names,
        fft_size=cfg.fft_size,
        hop_size=cfg.hop_size,
        window=cfg.window,
        power_bins=tuple(power_bins),
        warnings=tuple(warnings),
    )
