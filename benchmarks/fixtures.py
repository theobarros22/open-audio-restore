"""Deterministic seeded WAV fixtures for contract tests and baseline benchmarks."""
from __future__ import annotations

from array import array
import math
from pathlib import Path
import random
import sys
import wave

DEFAULT_FIXTURE_RATE_HZ = 16000
NOISE_PREFIX_FRAMES = 9600  # 0.6 s at 16 kHz (>= 4 * 2048 for stable noise profile)


def _clamp_pcm16(value: float) -> int:
    q = int(round(value))
    if q < -32768:
        return -32768
    if q > 32767:
        return 32767
    return q


def _write_pcm16_wav(
    path: Path,
    rate_hz: int,
    channels: int,
    channel_samples: tuple[list[int], ...],
) -> Path:
    if channels not in (1, 2) or len(channel_samples) != channels:
        raise ValueError("channel_samples must match channels (1 or 2).")
    n_frames = len(channel_samples[0])
    if any(len(ch) != n_frames for ch in channel_samples):
        raise ValueError("All channels must have identical frame counts.")

    if channels == 1:
        interleaved = array("h", channel_samples[0])
    else:
        left, right = channel_samples
        interleaved = array("h", [0]) * (n_frames * 2)
        interleaved[0::2] = array("h", left)
        interleaved[1::2] = array("h", right)

    if sys.byteorder != "little":
        interleaved.byteswap()

    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, rate_hz, 0, "NONE", ""))
        wav.writeframes(interleaved.tobytes())
    return path


def _sine_wave(
    n_frames: int,
    rate_hz: int,
    freq_hz: float,
    amplitude: float,
    phase: float = 0.0,
) -> list[int]:
    step = math.tau * freq_hz / rate_hz
    return [_clamp_pcm16(amplitude * math.sin(step * i + phase)) for i in range(n_frames)]


def _generate_voice_noise_pair(
    out_dir: Path,
    seed: int,
    rate_hz: int = DEFAULT_FIXTURE_RATE_HZ,
) -> tuple[Path, Path]:
    """Generate deterministic speech-like harmonic bursts and a noisy mixture with noise prefix."""
    rng = random.Random(seed)
    total_frames = int(2.4 * rate_hz)  # 38400 frames (0.6 s noise prefix + 1.8 s speech bursts)
    clean_float = [0.0] * total_frames

    # Four deterministic voiced syllables after the 0.6 s stationary noise prefix.
    syllables = (
        (int(0.70 * rate_hz), int(1.05 * rate_hz), 145.0),
        (int(1.15 * rate_hz), int(1.50 * rate_hz), 172.0),
        (int(1.62 * rate_hz), int(1.98 * rate_hz), 158.0),
        (int(2.06 * rate_hz), int(2.32 * rate_hz), 190.0),
    )
    harmonics = (
        (1.0, 1.00),
        (2.0, 0.62),
        (3.0, 0.38),
        (4.0, 0.22),
        (5.0, 0.12),
    )
    base_amp = 9500.0
    for start, end, f0 in syllables:
        length = end - start
        if length <= 0:
            continue
        for idx in range(length):
            # Smooth raised-cosine syllable envelope to avoid boundary clicks.
            env = 0.5 - 0.5 * math.cos(math.tau * idx / length)
            t = (start + idx) / rate_hz
            # Gentle pitch contour mimicking natural inflection.
            inst_f0 = f0 * (1.0 + 0.04 * math.sin(math.tau * idx / length))
            val = 0.0
            for mult, weight in harmonics:
                val += weight * math.sin(math.tau * inst_f0 * mult * t)
            clean_float[start + idx] += base_amp * env * val

    # Stationary background noise (white + subtle powerline hum) across the entire clip.
    hum_phase_1 = rng.uniform(0.0, math.tau)
    hum_phase_2 = rng.uniform(0.0, math.tau)
    noisy_pcm: list[int] = [0] * total_frames
    clean_pcm: list[int] = [0] * total_frames
    for i in range(total_frames):
        t = i / rate_hz
        white = rng.gauss(0.0, 1200.0)
        hum = 650.0 * math.sin(math.tau * 60.0 * t + hum_phase_1) + 320.0 * math.sin(
            math.tau * 180.0 * t + hum_phase_2
        )
        noise = white + hum
        clean_pcm[i] = _clamp_pcm16(clean_float[i])
        noisy_pcm[i] = _clamp_pcm16(clean_float[i] + noise)

    clean_path = _write_pcm16_wav(out_dir / "clean_ref.wav", rate_hz, 1, (clean_pcm,))
    noisy_path = _write_pcm16_wav(out_dir / "noisy_mix.wav", rate_hz, 1, (noisy_pcm,))
    return clean_path, noisy_path


def generate_fixtures(out_dir: Path | str, seed: int = 12345) -> dict[str, Path]:
    """Deterministically generate standard WAV fixtures into `out_dir`.

    Returns a mapping from fixture name to its generated file path.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    rate_hz = DEFAULT_FIXTURE_RATE_HZ

    # 1. silence.wav (stereo, 16 kHz, 1.0 s)
    zeros = [0] * rate_hz
    silence_path = _write_pcm16_wav(target_dir / "silence.wav", rate_hz, 2, (zeros, zeros))

    # 2. impulse.wav (stereo, 16 kHz, impulses at first/middle/last frame)
    imp_frames = rate_hz
    imp_l = [0] * imp_frames
    imp_r = [0] * imp_frames
    for pos, val in ((0, 24000), (imp_frames // 2, 24000), (imp_frames - 1, 24000)):
        imp_l[pos] = val
        imp_r[pos] = -val
    impulse_path = _write_pcm16_wav(target_dir / "impulse.wav", rate_hz, 2, (imp_l, imp_r))

    # 3. channel_tones.wav (stereo, 16 kHz, 440 Hz L / 880 Hz R)
    tone_l = _sine_wave(rate_hz, rate_hz, 440.0, 16000.0)
    tone_r = _sine_wave(rate_hz, rate_hz, 880.0, 16000.0)
    channel_tones_path = _write_pcm16_wav(
        target_dir / "channel_tones.wav", rate_hz, 2, (tone_l, tone_r)
    )

    # 4. antiphase.wav (stereo, 16 kHz, L = +1000 Hz, R = -1000 Hz)
    anti_l = _sine_wave(rate_hz, rate_hz, 1000.0, 16000.0)
    anti_r = [-sample for sample in anti_l]
    antiphase_path = _write_pcm16_wav(
        target_dir / "antiphase.wav", rate_hz, 2, (anti_l, anti_r)
    )

    # 5. truncated.wav (stereo header claiming 4000 frames, body truncated at 1500 frames)
    trunc_full_frames = 4000
    trunc_keep_frames = 1500
    trunc_l = _sine_wave(trunc_full_frames, rate_hz, 500.0, 12000.0)
    trunc_r = _sine_wave(trunc_full_frames, rate_hz, 750.0, 12000.0)
    truncated_path = _write_pcm16_wav(
        target_dir / "truncated.wav", rate_hz, 2, (trunc_l, trunc_r)
    )
    full_bytes = truncated_path.read_bytes()
    header_len = len(full_bytes) - trunc_full_frames * 4
    truncated_path.write_bytes(full_bytes[: header_len + trunc_keep_frames * 4])

    # 6. short_profile.wav (mono, 16 kHz, 0.2 s)
    short_rng = random.Random(seed + 1)
    short_frames = int(0.2 * rate_hz)
    short_samples = [_clamp_pcm16(short_rng.gauss(0.0, 900.0)) for _ in range(short_frames)]
    short_profile_path = _write_pcm16_wav(
        target_dir / "short_profile.wav", rate_hz, 1, (short_samples,)
    )

    # 7. voice_noise_pair (clean_ref.wav + noisy_mix.wav)
    clean_ref_path, noisy_mix_path = _generate_voice_noise_pair(
        target_dir, seed=seed, rate_hz=rate_hz
    )

    return {
        "silence": silence_path,
        "impulse": impulse_path,
        "channel_tones": channel_tones_path,
        "antiphase": antiphase_path,
        "truncated": truncated_path,
        "short_profile": short_profile_path,
        "clean_ref": clean_ref_path,
        "noisy_mix": noisy_mix_path,
    }
