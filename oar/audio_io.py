"""Chunked 16-bit PCM WAV probing, streaming, and stereo splitting."""
from __future__ import annotations

from array import array
from collections.abc import Iterator
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import wave

from oar.timeline import AudioInfo, SampleSpan

DEFAULT_BLOCK_FRAMES = 65536


@dataclass(frozen=True)
class AudioBlock:
    """Contiguous block of raw little-endian 16-bit PCM frames."""

    start_frame: int
    frames: int
    channels: int
    rate_hz: int
    pcm16: bytes

    def deinterleave_pcm16(self) -> tuple[bytes, ...]:
        if self.channels == 1:
            return (self.pcm16,)
        if self.channels == 2:
            samples = array("h")
            samples.frombytes(self.pcm16)
            return (samples[0::2].tobytes(), samples[1::2].tobytes())
        raise ValueError("Expected mono or stereo AudioBlock.")


def _validate_block_frames(block_frames: int) -> None:
    if isinstance(block_frames, bool) or not isinstance(block_frames, int) or block_frames <= 0:
        raise ValueError("block_frames must be a positive integer.")


def _validate_wav(wav: wave.Wave_read) -> tuple[int, int, int]:
    channels = wav.getnchannels()
    rate = wav.getframerate()
    frames = wav.getnframes()
    if (
        wav.getcomptype() != "NONE"
        or channels not in (1, 2)
        or wav.getsampwidth() != 2
        or rate <= 0
        or frames <= 0
    ):
        raise ValueError("Expected a nonempty mono or stereo 16-bit PCM WAV.")
    return rate, channels, frames


def probe(path: Path | str) -> AudioInfo:
    """Inspect and validate a mono or stereo 16-bit PCM WAV file."""
    source_path = Path(path)
    with wave.open(str(source_path), "rb") as wav:
        rate, channels, frames = _validate_wav(wav)
    return AudioInfo(
        path=source_path,
        rate_hz=rate,
        channels=channels,
        frames=frames,
        sample_width=2,
    )


def _iter_blocks(
    path: Path | str,
    span: SampleSpan | None,
    block_frames: int,
) -> Iterator[AudioBlock]:
    with wave.open(str(path), "rb") as wav:
        rate, channels, total_frames = _validate_wav(wav)
        target = SampleSpan(0, total_frames) if span is None else span
        target.validate_for(total_frames)
        if target.frames == 0:
            return
        if target.start_frame > 0:
            wav.setpos(target.start_frame)
        current = target.start_frame
        while current < target.end_frame:
            to_read = min(block_frames, target.end_frame - current)
            raw = wav.readframes(to_read)
            expected_bytes = to_read * channels * 2
            if len(raw) != expected_bytes:
                raise ValueError("Truncated WAV data.")
            yield AudioBlock(
                start_frame=current,
                frames=to_read,
                channels=channels,
                rate_hz=rate,
                pcm16=raw,
            )
            current += to_read


def read_blocks(
    path: Path | str,
    span: SampleSpan | None = None,
    block_frames: int = DEFAULT_BLOCK_FRAMES,
) -> Iterator[AudioBlock]:
    """Stream 16-bit PCM WAV frames in bounded blocks."""
    _validate_block_frames(block_frames)
    return _iter_blocks(path, span, block_frames)


def _publish_without_overwrite(
    temp_path: Path,
    dest_path: Path,
    published: list[Path],
    temp_paths: list[Path],
) -> None:
    if os.name == "nt":
        os.rename(temp_path, dest_path)
        published.append(dest_path)
        temp_paths.remove(temp_path)
    else:
        os.link(temp_path, dest_path)
        published.append(dest_path)
        os.unlink(temp_path)
        temp_paths.remove(temp_path)


def split_wav(
    source: Path | str,
    output_dir: Path | str,
    block_frames: int = DEFAULT_BLOCK_FRAMES,
) -> tuple[Path, Path]:
    """Split a stereo 16-bit PCM WAV into L.wav and R.wav in a single streaming pass."""
    _validate_block_frames(block_frames)
    info = probe(source)
    if info.channels != 2:
        raise ValueError("L/R split requires a stereo WAV.")

    out_dir = Path(output_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError("Output path is not a directory.")

    left_path = out_dir / "L.wav"
    right_path = out_dir / "R.wav"
    if os.path.lexists(left_path) or os.path.lexists(right_path):
        raise ValueError("An output file already exists.")

    created_dir = not out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)

    temp_paths: list[Path] = []
    published: list[Path] = []
    left_file = None
    right_file = None
    left_wav = None
    right_wav = None
    try:
        left_file = tempfile.NamedTemporaryFile(
            dir=out_dir, prefix=".oar-split-", suffix=".tmp", delete=False
        )
        left_temp = Path(left_file.name)
        temp_paths.append(left_temp)

        right_file = tempfile.NamedTemporaryFile(
            dir=out_dir, prefix=".oar-split-", suffix=".tmp", delete=False
        )
        right_temp = Path(right_file.name)
        temp_paths.append(right_temp)

        left_wav = wave.open(left_file, "wb")
        left_wav.setparams((1, 2, info.rate_hz, 0, "NONE", ""))

        right_wav = wave.open(right_file, "wb")
        right_wav.setparams((1, 2, info.rate_hz, 0, "NONE", ""))

        written_frames = 0
        for block in read_blocks(source, block_frames=block_frames):
            left_bytes, right_bytes = block.deinterleave_pcm16()
            left_wav.writeframesraw(left_bytes)
            right_wav.writeframesraw(right_bytes)
            written_frames += block.frames

        left_wav.close()
        left_wav = None
        right_wav.close()
        right_wav = None
        left_file.close()
        left_file = None
        right_file.close()
        right_file = None

        if written_frames != info.frames:
            raise ValueError("Truncated WAV data.")

        _publish_without_overwrite(left_temp, left_path, published, temp_paths)
        _publish_without_overwrite(right_temp, right_path, published, temp_paths)

        return (left_path, right_path)
    except BaseException:
        for handle in (left_wav, right_wav, left_file, right_file):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
        for path in temp_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        for path in published:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        if created_dir:
            try:
                out_dir.rmdir()
            except OSError:
                pass
        raise
