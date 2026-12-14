"""Analyze and restore audio files (16/24/32-bit PCM WAV natively; other formats via a working copy)."""
import argparse
from array import array
import cmath
from functools import cache
import math
import os
from pathlib import Path
import subprocess
import sys
import wave

from oar.audio_io import probe, split_wav
from oar.ingest import conform_audio
from oar.profile import learn_profile
from oar.render import ProfileDenoiseOp, RenderCancelled, RenderRequest, render
from oar.spectral import StftConfig
from oar.timeline import SampleSpan

SIZE = 2048
HOP = SIZE // 4
WINDOW = [0.5 - 0.5 * math.cos(math.tau * i / SIZE) for i in range(SIZE)]


@cache
def fft_tables():
    bits = SIZE.bit_length() - 1
    order = [int(f"{i:0{bits}b}"[::-1], 2) for i in range(SIZE)]
    roots = [cmath.exp(-1j * math.tau * i / SIZE) for i in range(SIZE // 2)]
    return order, roots


def fft(values):
    order, roots = fft_tables()
    data = [complex(values[i]) for i in order]
    width = 2
    while width <= SIZE:
        half = width // 2
        for base in range(0, SIZE, width):
            for i in range(half):
                a = base + i
                b = a + half
                odd = data[b] * roots[i * (SIZE // width)]
                data[a], data[b] = data[a] + odd, data[a] - odd
        width *= 2
    return data


def reduce_noise(samples, start, end, db):
    profile = [0.0] * SIZE
    offsets = range(start, end - SIZE + 1, HOP)
    for offset in offsets:
        bins = fft([sample * weight for sample, weight in zip(samples[offset:offset + SIZE], WINDOW)])
        for i, value in enumerate(bins):
            profile[i] += abs(value) ** 2 / len(offsets)

    output = array("d", [0.0]) * len(samples)
    normalization = array("d", [0.0]) * len(samples)
    minimum_gain = 10 ** (-db / 20)
    previous = None
    for offset in range(HOP - SIZE, len(samples), HOP):
        low = max(0, -offset)
        high = min(SIZE, len(samples) - offset)
        frame = [0.0] * SIZE
        for i in range(low, high):
            frame[i] = samples[offset + i] * WINDOW[i]
        bins = fft(frame)
        # Smooth the mask to reduce isolated tonal artifacts between neighboring bins.
        gains = [
            max(minimum_gain, math.sqrt(max(0.0, 1 - 2.1 * noise / max(1e-12, abs(value) ** 2))))
            for value, noise in zip(bins, profile)
        ]
        gains = [
            0.025 * gains[i - 1] + 0.95 * gain + 0.025 * gains[(i + 1) % SIZE]
            for i, gain in enumerate(gains)
        ]
        if previous is not None:
            # Open quickly on transients and increase attenuation gradually.
            gains = [gain if gain >= old else 0.88 * gain + 0.12 * old for gain, old in zip(gains, previous)]
        previous = gains
        inverted = fft([value.conjugate() * gain for value, gain in zip(bins, gains)])
        for i in range(low, high):
            output[offset + i] += inverted[i].real * WINDOW[i] / SIZE
            normalization[offset + i] += WINDOW[i] ** 2
    return array("h", (
        max(-32768, min(32767, round(value / weight)))
        for value, weight in zip(output, normalization)
    ))


def pcm(data):
    samples = array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def write_wav(path, rate, channels, samples):
    if sys.byteorder != "little":
        samples.byteswap()
    with path.open("xb") as stream, wave.open(stream, "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", ""))
        wav.writeframes(samples.tobytes())


def voice(args):
    """Enhance speech with the local DeepFilterNet3 model (no network, no fallback)."""
    from oar.backends.voice import VOICE_MODEL_MANIFESTS, VoiceEnhanceConfig, VoiceModelAdapter

    if not 0 <= args.limit_db <= 60:
        raise ValueError("--limit-db must be between 0 (no limit) and 60.")
    outputs = {"treated": args.output}
    if args.residual is not None:
        outputs["residual"] = args.residual
    adapter = VoiceModelAdapter(VOICE_MODEL_MANIFESTS["deepfilternet3-cpu"], models_dir=args.models_dir)
    config = VoiceEnhanceConfig(
        dry_wet=args.mix,
        attenuation_limit_db=args.limit_db or None,
        allow_resample=True,
        allow_classic_fallback=False,
    )
    result = adapter.process(args.source, config=config, output_paths=outputs)
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("split", "spectrum", "denoise", "voice"):
        command = commands.add_parser(name)
        command.add_argument("source", type=Path)
        command.add_argument("output", type=Path)
        if name == "spectrum":
            command.add_argument("--no-legend", action="store_true")
        if name == "denoise":
            command.add_argument("--profile-start", type=float, required=True)
            command.add_argument("--profile-end", type=float, required=True)
            command.add_argument("--db", type=float, default=12)
            command.add_argument("--residual", type=Path, default=None)
        if name == "voice":
            command.add_argument("--limit-db", type=float, default=12,
                                 help="maximum noise attenuation in dB (0 = no limit)")
            command.add_argument("--mix", type=float, default=1.0,
                                 help="share of the enhanced signal, 0.0 to 1.0")
            command.add_argument("--residual", type=Path, default=None)
            command.add_argument("--models-dir", type=Path, default=None)
    args = parser.parse_args()

    try:
        if args.command in ("split", "denoise", "voice"):
            conformed = conform_audio(args.source)
            for warning in conformed.warnings:
                print(f"warning: {warning}", file=sys.stderr)
            if conformed.converted:
                print(f"using 24-bit PCM working copy of {conformed.source_format}: {conformed.working}",
                      file=sys.stderr)
            args.source = conformed.working

        if args.command == "split":
            split_wav(args.source, args.output)
            return 0

        if args.command == "voice":
            return voice(args)

        info = probe(args.source)
        channels = info.channels
        rate = info.rate_hz
        frames = info.frames

        if args.command == "denoise":
            if not 0 <= args.profile_start < args.profile_end <= info.duration_s or not 0 < args.db <= 30:
                raise ValueError("Choose a profile within the audio and attenuation above 0 and at most 30 dB.")
            start = round(args.profile_start * rate)
            end = round(args.profile_end * rate)
            if end - start < SIZE:
                raise ValueError(f"Noise profile needs at least {SIZE / rate:.3f} seconds.")
            if os.path.lexists(args.output):
                raise ValueError("Output already exists.")
            if args.residual is not None and os.path.lexists(args.residual):
                raise ValueError("Output already exists.")
            cfg = StftConfig(fft_size=SIZE, hop_size=HOP)
            profile = learn_profile(
                args.source,
                SampleSpan(start, end),
                config=cfg,
                info=info,
            )
            outputs = ("treated", "residual") if args.residual is not None else ("treated",)
            output_paths = {"treated": args.output}
            if args.residual is not None:
                output_paths["residual"] = args.residual
            render(
                RenderRequest(
                    source=args.source,
                    operations=(ProfileDenoiseOp(profile_id=profile.profile_id, limit_db=args.db),),
                    outputs=outputs,
                    output_paths=output_paths,
                    profiles={profile.profile_id: profile},
                    config=cfg,
                )
            )
            return 0

        names = info.channel_names
        paths = [args.output / f"{name}.png" for name in names]
        if any(path.exists() for path in paths):
            raise ValueError("An output file already exists.")
        args.output.mkdir(parents=True, exist_ok=True)
        for index, path in enumerate(paths):
            graph = f"pan=mono|c0=c{index},showspectrumpic=s=1024x512:win_func=hann:drange=85:legend={int(not args.no_legend)}"
            subprocess.run([
                "ffmpeg", "-nostdin", "-n", "-loglevel", "error", "-i", str(args.source.resolve()),
                "-lavfi", graph, "-frames:v", "1", "-update", "1", str(path.resolve()),
            ], check=True)
        return 0
    except (ValueError, OSError, EOFError, RuntimeError, wave.Error, subprocess.CalledProcessError,
            RenderCancelled) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())

