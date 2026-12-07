"""Core audio I/O, timeline, spectral, profile, render, and project primitives."""
from oar.audio_io import (
    DEFAULT_BLOCK_FRAMES,
    AudioBlock,
    probe,
    read_blocks,
    split_wav,
)
from oar.profile import (
    NoiseProfile,
    learn_profile,
)
from oar.project import (
    Project,
    load_project,
    resolve_project_source,
    save_project,
)
from oar.render import (
    ProfileDenoiseOp,
    RenderCancelled,
    RenderRequest,
    RenderResult,
    SpectralGainOp,
    render,
    write_wav_atomic,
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
    "NoiseProfile",
    "PALETTES",
    "ProfileDenoiseOp",
    "Project",
    "RenderCancelled",
    "RenderRequest",
    "RenderResult",
    "SampleSpan",
    "SourceFingerprint",
    "SpectralGainOp",
    "SpectrogramCache",
    "SpectrogramTile",
    "SpectrogramView",
    "StftConfig",
    "analyze_tile",
    "choose_level",
    "frame_to_seconds",
    "learn_profile",
    "load_project",
    "probe",
    "read_blocks",
    "render",
    "render_ppm",
    "resolve_project_source",
    "save_project",
    "seconds_to_frame",
    "split_wav",
    "write_wav_atomic",
]
