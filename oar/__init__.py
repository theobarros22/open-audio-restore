"""Core audio I/O, timeline, and spectral primitives for open-audio-restore."""
from oar.audio_io import (
    DEFAULT_BLOCK_FRAMES,
    AudioBlock,
    probe,
    read_blocks,
    split_wav,
)
from oar.spectral import (
    PALETTES,
    SourceFingerprint,
    SpectrogramCache,
    SpectrogramTile,
    SpectrogramView,
    StftConfig,
    analyze_tile,
    choose_level,
    render_ppm,
)
from oar.timeline import (
    AudioInfo,
    FrequencyBand,
    SampleSpan,
    frame_to_seconds,
    seconds_to_frame,
)

__all__ = [
    "AudioBlock",
    "AudioInfo",
    "DEFAULT_BLOCK_FRAMES",
    "FrequencyBand",
    "PALETTES",
    "SampleSpan",
    "SourceFingerprint",
    "SpectrogramCache",
    "SpectrogramTile",
    "SpectrogramView",
    "StftConfig",
    "analyze_tile",
    "choose_level",
    "frame_to_seconds",
    "probe",
    "read_blocks",
    "render_ppm",
    "seconds_to_frame",
    "split_wav",
]
