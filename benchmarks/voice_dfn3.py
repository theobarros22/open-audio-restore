"""Real-time factor of the local DeepFilterNet3 voice path, end to end (WAV in -> WAV out).

    python -m benchmarks.voice_dfn3 [--seconds 120] [--out test-output/voice-bench]

Needs onnxruntime and the pinned model (python packaging/fetch_models.py).
The input is a deterministic synthetic voiced sound in white noise; RTF is
wall time divided by audio duration (lower is faster; 0.1 = 10x real time).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import wave

import numpy as np

from oar.backends.voice import VOICE_MODEL_MANIFESTS, VoiceEnhanceConfig, VoiceModelAdapter

CASES = (
    ("48k mono 16-bit", 48000, 1, 2),
    ("48k stereo 24-bit", 48000, 2, 3),
    ("44.1k stereo 24-bit (resampled)", 44100, 2, 3),
)


def _signal(seconds: float, rate: int) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    phase = 2 * np.pi * np.cumsum(140.0 * (1 + 0.05 * np.sin(2 * np.pi * 3 * t))) / rate
    voice = sum(np.sin(k * phase) / k for k in range(1, 30)) * (np.sin(2 * np.pi * 0.3 * t) ** 2)
    noise = np.random.default_rng(0).standard_normal(len(t)) * 0.02
    return 0.2 * voice / np.abs(voice).max() + noise


def _write(path: Path, data: np.ndarray, rate: int, channels: int, width: int) -> None:
    frames = np.repeat(data[:, None], channels, axis=1)
    bits = 8 * width
    ints = np.clip(np.rint(frames * (1 << (bits - 1))), -(1 << (bits - 1)), (1 << (bits - 1)) - 1).astype("<i4")
    raw = ints.astype("<i2").tobytes() if width == 2 else np.ascontiguousarray(
        ints.reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3]).tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setparams((channels, width, rate, 0, "NONE", ""))
        handle.writeframes(raw)


def _peak_rss_mb() -> float | None:
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=Path("test-output/voice-bench"))
    args = parser.parse_args()
    shutil.rmtree(args.out, ignore_errors=True)
    args.out.mkdir(parents=True)
    adapter = VoiceModelAdapter(VOICE_MODEL_MANIFESTS["deepfilternet3-cpu"])
    t0 = time.perf_counter()
    results = []
    for label, rate, channels, width in CASES:
        src = args.out / f"in-{rate}-{channels}-{width}.wav"
        _write(src, _signal(args.seconds, rate), rate, channels, width)
        start = time.perf_counter()
        result = adapter.process(
            src,
            config=VoiceEnhanceConfig(allow_resample=True, allow_classic_fallback=False),
            output_paths={"treated": args.out / f"out-{rate}-{channels}-{width}.wav"},
        )
        elapsed = time.perf_counter() - start
        results.append({
            "case": label,
            "seconds": args.seconds,
            "wall_s": round(elapsed, 2),
            "rtf": round(elapsed / args.seconds, 4),
            "backend": result.backend,
        })
        print(f"{label:34s} wall {elapsed:7.2f} s  RTF {elapsed / args.seconds:.4f}")
    report = {
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}".strip(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "first_call_includes_model_load": True,
        "total_s": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "results": results,
    }
    (args.out / "voice-bench.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
