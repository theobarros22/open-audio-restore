"""Run and validate an AI worker in a caller-owned temporary directory."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from oar.audio_io import probe, read_blocks
from oar.render import RenderCancelled
from oar.spectral import SourceFingerprint
from oar.timeline import SampleSpan


def run_ai_worker(command, request, is_cancelled=lambda: False):
    """Run a worker and return only complete WAVs matching the request."""
    if is_cancelled():
        raise RenderCancelled("AI processing cancelled.")
    engine = request.get("engine")
    names = {
        "deepfilter": ("treated", "residual"),
        "demucs": ("vocal", "accompaniment"),
    }.get(engine)
    if names is None:
        raise ValueError("Unknown AI engine.")
    directory = Path(request["output_dir"])
    if not directory.is_dir():
        raise ValueError("AI job directory does not exist.")
    source = Path(request["source"])
    info = probe(source)
    span = SampleSpan(request["start_frame"], request["end_frame"])
    span.validate_for(info.frames)
    if span.frames <= 0:
        raise ValueError("AI selection must contain audio.")
    fingerprint = SourceFingerprint.from_path(source)
    outputs = {name: directory / f"{name}.wav" for name in names}
    if any(os.path.lexists(path) for path in outputs.values()):
        raise FileExistsError("AI job output already exists.")
    request_path = directory / "ai-request.json"
    log_path = directory / "ai-worker.log"
    with request_path.open("x", encoding="utf-8") as stream:
        json.dump(request, stream, ensure_ascii=True)

    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log_path.open("xb") as log:
        process = subprocess.Popen(
            [*command, str(request_path)], stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
        )
        while True:
            if is_cancelled():
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise RenderCancelled("AI processing cancelled.")
            try:
                result = process.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                continue
    if is_cancelled():
        raise RenderCancelled("AI processing cancelled.")
    if result != 0:
        message = log_path.read_bytes()[-8192:].decode("utf-8", errors="replace")
        raise RuntimeError(f"AI worker failed ({result}): {message}")
    if SourceFingerprint.from_path(source) != fingerprint:
        raise ValueError("AI input changed during processing.")
    for output in outputs.values():
        output_info = probe(output)
        if (output_info.rate_hz, output_info.channels, output_info.frames) != (
            info.rate_hz, info.channels, span.frames
        ):
            raise ValueError("AI worker output format does not match the request.")
        frames = sum(block.frames for block in read_blocks(output))
        if frames != span.frames:
            raise ValueError("AI worker output is truncated.")
    return outputs
