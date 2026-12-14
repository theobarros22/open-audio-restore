"""Non-destructive render chain with a local neural voice stage in front of the DSP ops.

``VoiceEnhanceOp`` is a project operation like the classic ones, but it runs
first: every voice operation is applied to the original audio (whole file or
its span, crossfaded at the span edges) to produce a cached *voice stage* WAV
at the source bit depth. The classic operations (noise profiles, spectral
masks) are then rendered from that stage with the unchanged ``render()``.
The residual is always ``original - treated``. The original is only read.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any
import wave

import numpy as np

from oar.audio_io import DEFAULT_BLOCK_FRAMES, probe
from oar.dsp import pcm_block, quantize_pcm
from oar.render import (
    RenderCancelled,
    RenderRequest,
    RenderResult,
    render,
    write_wav_atomic,
)
from oar.spectral import SourceFingerprint
from oar.timeline import SampleSpan

VOICE_OP_TYPE = "voice_enhance"
EDGE_FADE_FRAMES = 480  # 10 ms at 48 kHz: smooth splice where a span starts or ends
_FULL_SCALE = 32768.0


def _real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


@dataclass(frozen=True)
class VoiceEnhanceOp:
    """Neural speech enhancement over a span (None = whole file), all channels."""

    span: SampleSpan | None = None
    limit_db: float | None = 12.0
    mix: float = 1.0
    model_id: str = "deepfilternet3-cpu"

    def __post_init__(self) -> None:
        if self.span is not None and not isinstance(self.span, SampleSpan):
            raise ValueError("span must be a SampleSpan or None.")
        if self.limit_db is not None and not (0.0 < _real(self.limit_db, "limit_db") <= 60.0):
            raise ValueError("limit_db must be None or satisfy 0 < limit_db <= 60.")
        if not (0.0 <= _real(self.mix, "mix") <= 1.0):
            raise ValueError("mix must satisfy 0 <= mix <= 1.")
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": VOICE_OP_TYPE,
            "span": None if self.span is None else [self.span.start_frame, self.span.end_frame],
            "limit_db": None if self.limit_db is None else float(self.limit_db),
            "mix": float(self.mix),
            "model_id": self.model_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VoiceEnhanceOp:
        if not isinstance(data, Mapping) or data.get("type") != VOICE_OP_TYPE:
            raise ValueError("Expected operation type 'voice_enhance'.")
        raw_span = data.get("span")
        if raw_span is None:
            span = None
        elif isinstance(raw_span, (list, tuple)) and len(raw_span) == 2:
            span = SampleSpan(raw_span[0], raw_span[1])
        else:
            raise ValueError("VoiceEnhanceOp 'span' must be null or a 2-element list.")
        return cls(
            span=span,
            limit_db=data.get("limit_db", 12.0),
            mix=data.get("mix", 1.0),
            model_id=data.get("model_id", "deepfilternet3-cpu"),
        )


def split_operations(operations: Sequence[Any]) -> tuple[tuple[VoiceEnhanceOp, ...], tuple[Any, ...]]:
    voice = tuple(op for op in operations if isinstance(op, VoiceEnhanceOp))
    classic = tuple(op for op in operations if not isinstance(op, VoiceEnhanceOp))
    return voice, classic


def default_adapter(model_id: str):
    from oar.backends.voice import VOICE_MODEL_MANIFESTS, VoiceModelAdapter

    return VoiceModelAdapter(VOICE_MODEL_MANIFESTS[model_id])


_ADAPTERS: dict[str, Any] = {}
_ADAPTERS_LOCK = threading.Lock()


def _shared_adapter(model_id: str):
    """One adapter per model so the ONNX sessions load once per process."""
    with _ADAPTERS_LOCK:
        if model_id not in _ADAPTERS:
            _ADAPTERS[model_id] = default_adapter(model_id)
        return _ADAPTERS[model_id]


def voice_model_status(model_id: str = "deepfilternet3-cpu") -> dict[str, Any]:
    return _shared_adapter(model_id).describe()


class VoiceStageCache:
    """Keeps the most recent voice-stage WAVs so previews and exports reuse them."""

    def __init__(self, directory: Path | str, max_entries: int = 2) -> None:
        self.directory = Path(directory)
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._order: list[str] = []

    def key(self, fingerprint: SourceFingerprint, ops: Sequence[VoiceEnhanceOp], width: int) -> str:
        payload = json.dumps(
            {"src": [fingerprint.path, fingerprint.size, fingerprint.mtime_ns],
             "ops": [op.to_dict() for op in ops], "width": width},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    def get(self, key: str) -> Path | None:
        path = self.directory / f"voice-{key}.wav"
        with self._lock:
            if path.is_file():
                if key in self._order:
                    self._order.remove(key)
                self._order.append(key)
                return path
        return None

    def put(self, key: str, built: Path) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"voice-{key}.wav"
        with self._lock:
            os.replace(built, target)
            if key in self._order:
                self._order.remove(key)
            self._order.append(key)
            while len(self._order) > self.max_entries:
                old = self._order.pop(0)
                try:
                    (self.directory / f"voice-{old}.wav").unlink(missing_ok=True)
                except OSError:
                    pass
        return target


def _read_frames(handle: wave.Wave_read, start: int, count: int, channels: int, width: int) -> np.ndarray:
    handle.setpos(start)
    return pcm_block(handle.readframes(count), channels, width)


def build_voice_stage(
    source: Path,
    voice_ops: Sequence[VoiceEnhanceOp],
    destination: Path,
    *,
    adapter_for: Callable[[str], Any] = _shared_adapter,
    on_progress: Callable[[float], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> tuple[str, ...]:
    """Write ``source`` with every voice op applied (in order) to ``destination``.

    Each op is computed from the original; a later op wins where spans overlap.
    Returns the adapter warnings.
    """
    from oar.backends.voice import VoiceEnhanceConfig

    info = probe(source)
    warnings: list[str] = []
    work = Path(tempfile.mkdtemp(prefix="oar-voice-stage-", dir=destination.parent))
    try:
        treated: list[tuple[SampleSpan, Path]] = []
        for index, op in enumerate(voice_ops):
            span = op.span or SampleSpan(0, info.frames)
            span.validate_for(info.frames)
            if span.frames <= 0:
                continue
            out = work / f"op{index}.wav"

            def progress(event: dict, index: int = index) -> None:
                if on_progress is not None:
                    done = (index + float(event.get("progress", 0.0))) / len(voice_ops)
                    on_progress(0.95 * done)

            result = adapter_for(op.model_id).process(
                source,
                span,
                VoiceEnhanceConfig(
                    dry_wet=op.mix,
                    attenuation_limit_db=op.limit_db,
                    allow_resample=True,
                    allow_classic_fallback=False,
                ),
                output_paths={"treated": out},
                on_event=progress,
                is_cancelled=is_cancelled,
            )
            warnings.extend(result.warnings)
            treated.append((span, out))

        handles = [wave.open(str(path), "rb") for _, path in treated]
        try:
            with wave.open(str(source), "rb") as original:

                def chunks():
                    for a in range(0, info.frames, DEFAULT_BLOCK_FRAMES):
                        if is_cancelled is not None and is_cancelled():
                            raise RenderCancelled("Voice stage cancelled.")
                        b = min(info.frames, a + DEFAULT_BLOCK_FRAMES)
                        block = _read_frames(original, a, b - a, info.channels, info.sample_width)
                        for (span, _), handle in zip(treated, handles):
                            lo, hi = max(a, span.start_frame), min(b, span.end_frame)
                            if hi <= lo:
                                continue
                            wet = _read_frames(handle, lo - span.start_frame, hi - lo,
                                               info.channels, info.sample_width)
                            # Raised-cosine splice inside the span at edges that are not file edges.
                            pos = np.arange(lo, hi)
                            w = np.ones(hi - lo)
                            fade = min(EDGE_FADE_FRAMES, max(1, span.frames // 4))
                            if span.start_frame > 0:
                                w = np.minimum(w, np.clip((pos - span.start_frame + 0.5) / fade, 0, 1))
                            if span.end_frame < info.frames:
                                w = np.minimum(w, np.clip((span.end_frame - pos - 0.5) / fade, 0, 1))
                            w = 0.5 - 0.5 * np.cos(np.pi * w)
                            dry = block[lo - a : hi - a]
                            block[lo - a : hi - a] = dry + (wet - dry) * w[:, None]
                        data, _ = quantize_pcm(block.reshape(-1), info.sample_width)
                        yield data

                write_wav_atomic(destination, info.rate_hz, info.channels, chunks(),
                                 sample_width=info.sample_width)
        finally:
            for handle in handles:
                handle.close()
        if on_progress is not None:
            on_progress(1.0)
        return tuple(warnings)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def render_with_voice(
    request: RenderRequest,
    voice_ops: Sequence[VoiceEnhanceOp],
    *,
    cache: VoiceStageCache,
    on_event: Callable[[dict], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    adapter_for: Callable[[str], Any] = _shared_adapter,
) -> RenderResult:
    """Render ``request`` (classic ops only) on top of the voice stage.

    Supports the same span/channels/outputs/sample_width contract as
    ``render()``; residual is computed against the original source.
    """
    if not voice_ops:
        return render(request, on_event=on_event, is_cancelled=is_cancelled)

    def emit(progress: float) -> None:
        if on_event is not None:
            on_event({"stage": "voice", "progress": max(0.0, min(1.0, progress))})

    source = request.source
    fingerprint = SourceFingerprint.from_path(source)
    if request.expected_fingerprint is not None and fingerprint != request.expected_fingerprint:
        raise ValueError("Source WAV changed since it was opened.")
    info = probe(source)
    key = cache.key(fingerprint, voice_ops, info.sample_width)
    stage = cache.get(key)
    warnings: list[str] = []
    if stage is None:
        cache.directory.mkdir(parents=True, exist_ok=True)
        building = cache.directory / f".building-{key}-{os.getpid()}-{threading.get_ident()}.wav"
        building.unlink(missing_ok=True)
        try:
            warnings.extend(build_voice_stage(
                source, voice_ops, building, adapter_for=adapter_for,
                on_progress=lambda p: emit(0.6 * p), is_cancelled=is_cancelled,
            ))
        except BaseException:
            building.unlink(missing_ok=True)
            raise
        if SourceFingerprint.from_path(source) != fingerprint:
            building.unlink(missing_ok=True)
            raise ValueError("Source WAV changed during voice processing.")
        stage = cache.put(key, building)
    else:
        warnings.append("Voice stage reused from cache.")

    want_residual = "residual" in request.outputs
    paths = dict(request.output_paths or {})
    tmp_dir = Path(tempfile.mkdtemp(prefix="oar-voice-render-", dir=cache.directory))
    try:
        treated_dest = paths.get("treated") or tmp_dir / "treated.wav"

        def render_event(event: dict) -> None:
            emit(0.6 + 0.35 * float(event.get("progress", 0.0)))

        stage_request = replace(
            request,
            source=stage,
            outputs=("treated",),
            output_paths={"treated": treated_dest},
            expected_fingerprint=SourceFingerprint.from_path(stage),
        )
        result = render(stage_request, on_event=render_event, is_cancelled=is_cancelled)
        output_paths = {}
        output_hashes = {}
        if "treated" in request.outputs:
            output_paths["treated"] = treated_dest
            output_hashes["treated"] = result.output_hashes["treated"]
        if want_residual:
            dest = paths.get("residual") or tmp_dir / "residual.wav"
            output_hashes["residual"] = _write_residual(
                source, treated_dest, result.span, request, info, dest, is_cancelled,
                fingerprint,
            )
            output_paths["residual"] = dest
        if "treated" not in request.outputs:
            Path(treated_dest).unlink(missing_ok=True)
        if SourceFingerprint.from_path(source) != fingerprint:
            for path in output_paths.values():
                Path(path).unlink(missing_ok=True)
            raise ValueError("Source WAV changed during voice processing.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    emit(1.0)
    return replace(
        result,
        source=source,
        output_paths=output_paths,
        output_hashes=output_hashes,
        warnings=(*warnings, *result.warnings),
        treated_float=None,
        residual_float=None,
    )


def _write_residual(source, treated, span, request, info, dest, is_cancelled, fingerprint) -> str:
    channels = request.channels if request.channels is not None else tuple(range(info.channels))
    width = request.sample_width or info.sample_width
    t_info = probe(treated)

    def check() -> None:
        if is_cancelled is not None and is_cancelled():
            raise RenderCancelled("Render cancelled.")
        if SourceFingerprint.from_path(source) != fingerprint:
            raise ValueError("Source WAV changed during voice processing.")

    with wave.open(str(source), "rb") as original, wave.open(str(treated), "rb") as out:

        def chunks():
            for a in range(0, span.frames, DEFAULT_BLOCK_FRAMES):
                check()
                n = min(DEFAULT_BLOCK_FRAMES, span.frames - a)
                dry = _read_frames(original, span.start_frame + a, n, info.channels,
                                   info.sample_width)[:, list(channels)]
                wet = _read_frames(out, a, n, t_info.channels, t_info.sample_width)
                data, _ = quantize_pcm((dry - wet).reshape(-1), width)
                yield data

        return write_wav_atomic(dest, info.rate_hz, len(channels), chunks(),
                                before_publish=check, sample_width=width)
