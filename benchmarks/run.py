"""Reproducible baseline benchmark runner for open-audio-restore."""
from __future__ import annotations

import argparse
from array import array
from collections.abc import Sequence
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any

from benchmarks.fixtures import NOISE_PREFIX_FRAMES, generate_fixtures
from oar.audio_io import probe, read_blocks, split_wav
from oar.profile import learn_profile
from oar.render import ProfileDenoiseOp, RenderRequest, render
from oar.spectral import StftConfig
from oar.timeline import SampleSpan

_PCM16_FULL_SCALE = 32768.0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _read_mono_float(path: Path) -> list[float]:
    info = probe(path)
    if info.channels != 1:
        raise ValueError(f"Expected mono WAV for {path}, got {info.channels} channels.")
    out: list[float] = []
    needs_swap = sys.byteorder != "little"
    for block in read_blocks(path):
        samples = array("h")
        samples.frombytes(block.pcm16)
        if needs_swap:
            samples.byteswap()
        out.extend(float(s) / _PCM16_FULL_SCALE for s in samples)
    return out


def _peak_and_rms(samples: Sequence[float]) -> tuple[float, float]:
    if not samples:
        return 0.0, 0.0
    peak = 0.0
    sq_sum = 0.0
    for x in samples:
        ax = abs(x)
        if ax > peak:
            peak = ax
        sq_sum += x * x
    return peak, math.sqrt(sq_sum / len(samples))


def si_sdr_db(reference: Sequence[float], estimate: Sequence[float]) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in decibels."""
    n = len(reference)
    if n == 0 or n != len(estimate):
        raise ValueError("reference and estimate must be non-empty sequences of equal length.")

    ref_mean = sum(reference) / n
    est_mean = sum(estimate) / n

    s_energy = 0.0
    dot = 0.0
    s_zm = [0.0] * n
    e_zm = [0.0] * n
    for i in range(n):
        sv = float(reference[i]) - ref_mean
        ev = float(estimate[i]) - est_mean
        if not (math.isfinite(sv) and math.isfinite(ev)):
            raise ValueError("reference and estimate must contain only finite numbers.")
        s_zm[i] = sv
        e_zm[i] = ev
        s_energy += sv * sv
        dot += ev * sv

    if s_energy <= 1e-18:
        raise ValueError("reference signal must have non-zero energy.")

    alpha = dot / s_energy
    target_energy = 0.0
    noise_energy = 0.0
    for i in range(n):
        t = alpha * s_zm[i]
        err = e_zm[i] - t
        target_energy += t * t
        noise_energy += err * err

    return 10.0 * math.log10(max(target_energy, 1e-18) / max(noise_energy, 1e-18))


def run_baseline_benchmark(out_dir: Path | str, seed: int = 12345) -> dict[str, Any]:
    """Run the seeded baseline pipeline and return a JSON-serializable metrics report."""
    base_dir = Path(out_dir)
    fixtures_dir = base_dir / "fixtures"
    split_dir = base_dir / "split"
    render_dir = base_dir / "render"
    base_dir.mkdir(parents=True, exist_ok=True)

    # Clean previous benchmark outputs in the target directory so re-runs stay idempotent.
    for existing in (
        split_dir / "L.wav",
        split_dir / "R.wav",
        render_dir / "treated.wav",
        render_dir / "residual.wav",
    ):
        existing.unlink(missing_ok=True)

    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    t0 = time.perf_counter()
    try:
        fixtures = generate_fixtures(fixtures_dir, seed=seed)
        left_path, right_path = split_wav(fixtures["channel_tones"], split_dir)

        noisy_path = fixtures["noisy_mix"]
        clean_path = fixtures["clean_ref"]
        noisy_info = probe(noisy_path)

        stft_cfg = StftConfig()
        profile_span = SampleSpan(0, min(NOISE_PREFIX_FRAMES, noisy_info.frames))
        profile = learn_profile(
            noisy_path,
            profile_span,
            config=stft_cfg,
            profile_id="baseline-noise",
        )

        treated_path = render_dir / "treated.wav"
        residual_path = render_dir / "residual.wav"
        render_result = render(
            RenderRequest(
                source=noisy_path,
                operations=(ProfileDenoiseOp(profile_id=profile.profile_id, limit_db=12.0),),
                outputs=("treated", "residual"),
                output_paths={
                    "treated": treated_path,
                    "residual": residual_path,
                },
                profiles={profile.profile_id: profile},
                config=stft_cfg,
            ),
            return_samples=True,
        )
        elapsed_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not already_tracing:
            tracemalloc.stop()

    clean_samples = _read_mono_float(clean_path)
    noisy_samples = _read_mono_float(noisy_path)
    treated_samples = _read_mono_float(treated_path)

    peak, rms = _peak_and_rms(treated_samples)
    _, noisy_prefix_rms = _peak_and_rms(noisy_samples[: profile_span.end_frame])
    _, treated_prefix_rms = _peak_and_rms(treated_samples[: profile_span.end_frame])
    noise_reduction_db = 20.0 * math.log10(
        max(noisy_prefix_rms, 1e-12) / max(treated_prefix_rms, 1e-12)
    )

    speech_start = profile_span.end_frame
    input_sdr = si_sdr_db(clean_samples[speech_start:], noisy_samples[speech_start:])
    treated_sdr = si_sdr_db(clean_samples[speech_start:], treated_samples[speech_start:])

    input_sha256 = _sha256_file(noisy_path)
    output_sha256 = render_result.output_hashes["treated"]

    return {
        "schema_version": 1,
        "seed": seed,
        "python_version": sys.version.split()[0],
        "rate_hz": noisy_info.rate_hz,
        "frames": noisy_info.frames,
        "peak": round(peak, 6),
        "rms": round(rms, 6),
        "noise_reduction_db": round(noise_reduction_db, 4),
        "input_si_sdr_db": round(input_sdr, 4),
        "si_sdr_db": round(treated_sdr, 4),
        "si_sdr_improvement_db": round(treated_sdr - input_sdr, 4),
        "elapsed_s": round(elapsed_s, 6),
        "peak_ram_kib": round(peak_bytes / 1024.0, 2),
        "input_sha256": input_sha256,
        "output_sha256": output_sha256,
        "residual_sha256": render_result.output_hashes["residual"],
        "split_hashes": {
            "L": _sha256_file(left_path),
            "R": _sha256_file(right_path),
        },
        "fixture_hashes": {name: _sha256_file(path) for name, path in sorted(fixtures.items())},
        "clipped_samples": render_result.clipped_samples,
        "warnings": list(render_result.warnings),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run reproducible baseline audio restoration benchmarks."
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for fixtures, renders, and report.json.",
    )
    parser.add_argument(
        "--seed",
        default=12345,
        type=int,
        help="Deterministic RNG seed (default: 12345).",
    )
    args = parser.parse_args(argv)
    report = run_baseline_benchmark(args.out, seed=args.seed)
    report_path = Path(args.out) / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
