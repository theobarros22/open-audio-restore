"""Optional neural and DSP restoration backends for open-audio-restore."""
from __future__ import annotations

from oar.backends.deepfilter import DeepFilterRunner
from oar.backends.demucs import DemucsRunner
from oar.backends.stems import StemsConfig, StemsModelAdapter, StemsResult
from oar.backends.voice import (
    VOICE_MODEL_MANIFESTS,
    VoiceEnhanceConfig,
    VoiceModelAdapter,
    VoiceProcessResult,
)

__all__ = [
    "DeepFilterRunner",
    "DemucsRunner",
    "StemsConfig",
    "StemsModelAdapter",
    "StemsResult",
    "VOICE_MODEL_MANIFESTS",
    "VoiceEnhanceConfig",
    "VoiceModelAdapter",
    "VoiceProcessResult",
]
