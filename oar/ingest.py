"""Conform common audio inputs into the engine's 16-bit PCM WAV working format.

The restoration engine reads mono or stereo 16-bit PCM WAV. This module accepts
other inputs without touching the original file:

* 16-bit PCM WAV is used as is (no copy).
* 24-bit and 32-bit integer PCM WAV are reduced to 16 bits with the standard
  library (keeps the 16 most significant bits, no FFmpeg needed).
* Float WAV, FLAC, MP3, M4A/AAC, Ogg/Opus, AIFF and Wave64 are decoded by FFmpeg.
  If the decoded signal peaks above 0 dBFS, it is attenuated to -0.1 dBFS
  instead of being clipped, and the applied gain is reported.

The working copy is content-addressed by the source SHA-256 in a per-user cache
directory (``OAR_CONFORM_DIR`` overrides it), published atomically and never
overwritten.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import wave

from oar.audio_io import DEFAULT_BLOCK_FRAMES, _publish_without_overwrite, probe
from oar.timeline import AudioInfo

CONFORM_VERSION = 1
DEFAULT_CACHE_DIR = Path.home() / ".open-audio-restore" / "conformed"
CACHE_DIR_ENV = "OAR_CONFORM_DIR"
SUPPORTED_EXTENSIONS = (
    ".wav", ".wave", ".w64", ".flac", ".mp3", ".m4a", ".mp4", ".aac",
    ".ogg", ".oga", ".opus", ".aif", ".aiff",
)
# Demuxers FFmpeg may use for an input; anything else (playlists, concat,
# image sequences, network formats) is refused.
FFMPEG_FORMATS = "wav,w64,flac,mp3,mov,aac,ogg,aiff"
PEAK_TARGET_DB = -0.1
_WAV_MAX_DATA_BYTES = 0xFFFFFFFF - 1024
_PEAK_PATTERN = re.compile(r"Peak level dB:\s*(-?inf|[-+]?\d+(?:\.\d+)?)")


class ConformCancelled(Exception):
    """Raised when a conform job is cancelled cooperatively."""


@dataclass(frozen=True)
class ConformResult:
    source: Path
    working: Path
    method: str  # "native", "pcm-reduce" or "ffmpeg"
    source_format: str
    gain_db: float = 0.0
    cached: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def converted(self) -> bool:
        return self.method != "native"

    @property
    def info(self) -> AudioInfo:
        return probe(self.working)


def _never_cancelled() -> bool:
    return False


def _check_cancel(is_cancelled: Callable[[], bool]) -> None:
    if is_cancelled():
        raise ConformCancelled("Audio import cancelled.")


def is_native_pcm16(path: Path | str) -> bool:
    """Return True when the engine can read the file directly."""
    try:
        probe(path)
    except (OSError, EOFError, ValueError, wave.Error):
        return False
    return True


def _wav_int_layout(path: Path) -> tuple[int, int, int, int] | None:
    """Return (channels, rate, frames, sample_width) for a 24/32-bit integer PCM WAV."""
    try:
        with wave.open(str(path), "rb") as wav:
            channels, width = wav.getnchannels(), wav.getsampwidth()
            rate, frames = wav.getframerate(), wav.getnframes()
            if wav.getcomptype() != "NONE" or width not in (3, 4):
                return None
    except (OSError, EOFError, wave.Error):
        return None
    if channels not in (1, 2):
        raise ValueError(f"Only mono or stereo audio is supported; this file has {channels} channels.")
    if rate <= 0 or frames <= 0:
        raise ValueError("The audio file is empty.")
    return channels, rate, frames, width


def _sha256(path: Path, is_cancelled: Callable[[], bool]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 22):
            _check_cancel(is_cancelled)
            digest.update(chunk)
    return digest.hexdigest()


def _new_temp(cache_dir: Path) -> Path:
    handle = tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".oar-conform-", suffix=".tmp", delete=False)
    handle.close()
    return Path(handle.name)


def _reduce_pcm(source: Path, temp: Path, layout: tuple[int, int, int, int],
                is_cancelled: Callable[[], bool]) -> None:
    channels, rate, frames, width = layout
    written = 0
    with wave.open(str(source), "rb") as reader, temp.open("wb") as raw, wave.open(raw, "wb") as writer:
        writer.setparams((channels, 2, rate, 0, "NONE", ""))
        while written < frames:
            _check_cancel(is_cancelled)
            count = min(DEFAULT_BLOCK_FRAMES, frames - written)
            data = reader.readframes(count)
            if len(data) != count * channels * width:
                raise ValueError("Truncated WAV data.")
            out = bytearray(len(data) // width * 2)
            # Little-endian: the two most significant bytes are the last two of each sample.
            out[0::2] = data[width - 2::width]
            out[1::2] = data[width - 1::width]
            writer.writeframesraw(bytes(out))
            written += count


def _run(executable: str, args: list[str], is_cancelled: Callable[[], bool]) -> tuple[bytes, bytes]:
    _check_cancel(is_cancelled)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    with subprocess.Popen([executable, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, creationflags=flags) as process:
        try:
            while True:
                _check_cancel(is_cancelled)
                try:
                    output, errors = process.communicate(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            process.kill()
            process.communicate()
            raise
        if process.returncode:
            detail = errors.decode("utf-8", errors="replace").strip().splitlines()
            raise ValueError(f"{Path(executable).stem}: {detail[-1] if detail else process.returncode}")
    return output, errors


def _input_args(source: Path) -> list[str]:
    return ["-protocol_whitelist", "file", "-format_whitelist", FFMPEG_FORMATS, "-i", str(source)]


def _ffmpeg_tools(ffmpeg: str | None, ffprobe: str | None) -> tuple[str, str]:
    ffmpeg_bin = ffmpeg or shutil.which("ffmpeg")
    probe_bin = ffprobe or shutil.which("ffprobe")
    if not ffmpeg_bin or not probe_bin:
        raise ValueError(
            "This format needs FFmpeg and ffprobe on PATH. "
            "16-bit, 24-bit and 32-bit integer PCM WAV open without FFmpeg."
        )
    return ffmpeg_bin, probe_bin


def _ffprobe_audio(probe_bin: str, source: Path, is_cancelled: Callable[[], bool]) -> dict:
    data, _ = _run(probe_bin, ["-v", "error", "-select_streams", "a:0", "-show_entries",
                               "stream=codec_name,channels,sample_rate,duration:format=duration",
                               "-of", "json", *_input_args(source)], is_cancelled)
    parsed = json.loads(data or b"{}")
    streams = parsed.get("streams") or []
    if not streams:
        raise ValueError("No audio track found in this file.")
    stream = dict(streams[0])
    stream.setdefault("duration", (parsed.get("format") or {}).get("duration"))
    return stream


def _peak_db(ffmpeg_bin: str, source: Path, is_cancelled: Callable[[], bool]) -> float:
    _, errors = _run(ffmpeg_bin, ["-hide_banner", "-nostdin", "-nostats", "-loglevel", "info",
                                  *_input_args(source), "-map", "0:a:0", "-af",
                                  "astats=measure_perchannel=none:measure_overall=Peak_level",
                                  "-f", "null", "-"], is_cancelled)
    matches = _PEAK_PATTERN.findall(errors.decode("utf-8", errors="replace"))
    if not matches:
        raise ValueError("Could not measure the audio peak level.")
    value = matches[-1]
    return -math.inf if value.endswith("inf") else float(value)


def _ffmpeg_convert(source: Path, temp: Path, ffmpeg: str | None, ffprobe: str | None,
                    is_cancelled: Callable[[], bool]) -> tuple[str, float, list[str]]:
    ffmpeg_bin, probe_bin = _ffmpeg_tools(ffmpeg, ffprobe)
    stream = _ffprobe_audio(probe_bin, source, is_cancelled)
    channels = int(stream.get("channels") or 0)
    rate = int(stream.get("sample_rate") or 0)
    if channels not in (1, 2):
        raise ValueError(f"Only mono or stereo audio is supported; this file has {channels} channels.")
    if rate <= 0:
        raise ValueError("Unknown sample rate.")
    try:
        duration = float(stream.get("duration") or 0)
    except ValueError:
        duration = 0.0
    if duration * rate * channels * 2 > _WAV_MAX_DATA_BYTES:
        raise ValueError("The file is too long for a 16-bit WAV working copy (4 GiB limit).")

    warnings: list[str] = []
    gain_db = 0.0
    peak = _peak_db(ffmpeg_bin, source, is_cancelled)
    if peak > 0.0:
        gain_db = round(PEAK_TARGET_DB - peak, 3)
        warnings.append(
            f"Decoded audio peaked at {peak:+.2f} dBFS; attenuated by {-gain_db:.2f} dB to avoid clipping."
        )
    filters = []
    if gain_db:
        filters.append(f"volume={gain_db}dB")
    filters.append("aresample=osf=s16:dither_method=triangular")
    _run(ffmpeg_bin, ["-hide_banner", "-nostdin", "-loglevel", "error", "-y", *_input_args(source),
                      "-map", "0:a:0", "-vn", "-sn", "-dn", "-map_metadata", "-1",
                      "-af", ",".join(filters), "-c:a", "pcm_s16le", "-f", "wav", str(temp)], is_cancelled)
    fmt = f"{stream.get('codec_name', 'unknown')} {rate} Hz {channels} ch"
    return fmt, gain_db, warnings


def _sidecar(path: Path) -> Path:
    return path.with_suffix(".json")


def _load_cached(working: Path, source: Path) -> ConformResult | None:
    meta = _sidecar(working)
    if not working.is_file() or not meta.is_file():
        return None
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
        probe(working)
        return ConformResult(source=source, working=working, method=data["method"],
                             source_format=data["source_format"], gain_db=float(data["gain_db"]),
                             cached=True, warnings=tuple(data["warnings"]))
    except (OSError, ValueError, KeyError, TypeError, EOFError, wave.Error):
        return None


def conform_to_pcm16(
    source: Path | str,
    cache_dir: Path | str | None = None,
    *,
    ffmpeg: str | None = None,
    ffprobe: str | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> ConformResult:
    """Return a 16-bit PCM WAV the engine can read, converting into the cache when needed.

    The source file is only read. The working copy is never written over an
    existing file; a valid cached copy for the same content is reused.
    """
    cancelled = is_cancelled or _never_cancelled
    src = Path(source).resolve()
    if not src.is_file():
        raise ValueError("The audio file does not exist.")
    if is_native_pcm16(src):
        return ConformResult(source=src, working=src, method="native", source_format="PCM16 WAV")

    layout = _wav_int_layout(src)
    if cache_dir is None:
        cache_dir = os.environ.get(CACHE_DIR_ENV) or DEFAULT_CACHE_DIR
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    digest = _sha256(src, cancelled)
    working = cache / f"{digest[:24]}-v{CONFORM_VERSION}.wav"
    cached = _load_cached(working, src)
    if cached is not None:
        return cached
    if os.path.lexists(working) or os.path.lexists(_sidecar(working)):
        raise ValueError(f"A damaged working copy is in the way; remove it and try again: {working}")

    temps: list[Path] = []
    published: list[Path] = []
    try:
        temp = _new_temp(cache)
        temps.append(temp)
        if layout is not None:
            _reduce_pcm(src, temp, layout, cancelled)
            method = "pcm-reduce"
            source_format = f"PCM{layout[3] * 8} WAV {layout[1]} Hz {layout[0]} ch"
            gain_db, warnings = 0.0, []
        else:
            source_format, gain_db, warnings = _ffmpeg_convert(src, temp, ffmpeg, ffprobe, cancelled)
            method = "ffmpeg"
        _check_cancel(cancelled)
        probe(temp)
        result = ConformResult(source=src, working=working, method=method, source_format=source_format,
                               gain_db=gain_db, warnings=tuple(warnings))
        meta_temp = _new_temp(cache)
        temps.append(meta_temp)
        record = {k: v for k, v in asdict(result).items() if k not in ("source", "working", "cached")}
        record["warnings"] = list(result.warnings)
        record["conform_version"] = CONFORM_VERSION
        record["source_sha256"] = digest
        meta_temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        _publish_without_overwrite(temp, working, published, temps)
        _publish_without_overwrite(meta_temp, _sidecar(working), published, temps)
        return result
    except BaseException:
        for path in [*temps, *published]:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
