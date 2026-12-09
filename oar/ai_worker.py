"""Local AI processing entry point for the Studio's separate runtime."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

from oar.backends.deepfilter import DeepFilterRunner
from oar.backends.demucs import DemucsRunner
from oar.backends.stems import STEMS_MODEL_MANIFESTS, StemsConfig, StemsModelAdapter
from oar.backends.voice import VOICE_MODEL_MANIFESTS, VoiceEnhanceConfig, VoiceModelAdapter
from oar.timeline import SampleSpan


def run_request(request: dict) -> dict:
    """Process the exact frame span into a fresh, caller-owned directory."""
    if not isinstance(request, dict):
        raise ValueError("Request must be an object.")
    engine = request.get("engine")
    if engine not in ("deepfilter", "demucs"):
        raise ValueError("Unknown AI engine.")
    for key in ("source", "output_dir", "model"):
        if not isinstance(request.get(key), str) or not request[key].strip():
            raise ValueError(f"{key} must be a non-empty path.")
    start, end = request.get("start_frame"), request.get("end_frame")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (start, end)):
        raise ValueError("Frame limits must be integers.")
    span = SampleSpan(start, end)
    if span.frames <= 0:
        raise ValueError("Selection must contain audio.")
    source = Path(request["source"])
    output_dir = Path(request["output_dir"])
    if not output_dir.is_dir():
        raise ValueError("Output directory must already exist.")

    if engine == "deepfilter":
        manifest = replace(VOICE_MODEL_MANIFESTS["deepfilternet3-cpu"], delay_frames=0)
        runner = DeepFilterRunner(request["model"])
        adapter = VoiceModelAdapter(manifest, runner=runner)
        outputs = {"treated": output_dir / "treated.wav", "residual": output_dir / "residual.wav"}
        config = VoiceEnhanceConfig(allow_resample=True, attenuation_limit_db=None,
                                    allow_classic_fallback=False)
        adapter.process(source, span, config, output_paths=outputs)
    else:
        manifest = replace(STEMS_MODEL_MANIFESTS["mdx-net-inst-hq3-onnx"],
                           model_id="htdemucs", sample_rate_hz=44100, delay_frames=0)
        runner = DemucsRunner(request["model"])
        adapter = StemsModelAdapter(manifest, stereo_runner=runner)
        outputs = {"vocal": output_dir / "vocal.wav",
                   "accompaniment": output_dir / "accompaniment.wav"}
        adapter.process(source, span, StemsConfig(allow_resample=True), output_paths=outputs)
    return {"engine": engine, "outputs": {name: str(path) for name, path in outputs.items()}}


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: ai_worker REQUEST_JSON", file=sys.stderr)
        return 2
    request_path = Path(sys.argv[1])
    try:
        with request_path.open("r", encoding="utf-8") as stream:
            request = json.load(stream)
        result = run_request(request)
        print(json.dumps(result, ensure_ascii=True))
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
