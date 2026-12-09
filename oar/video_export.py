"""Copy an MP4 picture track, master AAC peaks and verify soundtrack timing locally."""
from __future__ import annotations

from array import array
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from oar.audio_io import _publish_without_overwrite
from oar.profile import fft_complex
from oar.render import RenderCancelled
from oar.spectral import SourceFingerprint


CORRELATION_RATE = 6000
SAMPLE_RATE = 48000
# EBU R128's text peak is rounded to 0.1 dB; leave one displayed step of margin.
PEAK_ACCEPTANCE = -1.1
LEVEL_PATTERN = re.compile(r"FTPK:\s*(.+?)\s+dBFS")
TIME_PATTERN = re.compile(r"\bt:\s*([\d.]+)")


@dataclass(frozen=True)
class SyncCheck:
    windows: int
    max_lag_ms: float


@dataclass(frozen=True)
class VideoExportResult:
    video_frames: int
    integrated_lufs: float
    true_peak_dbtp: float
    encode_attempts: int
    source_sync: SyncCheck | None
    output_sync: SyncCheck


def _check_cancel(is_cancelled):
    if is_cancelled():
        raise RenderCancelled("MP4 export cancelled.")


def _run(executable, args, is_cancelled):
    _check_cancel(is_cancelled)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    with subprocess.Popen([executable, *args], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags) as process:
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
    _check_cancel(is_cancelled)
    return output, errors


def _input(path):
    if path.suffix.lower() == ".wav":
        demuxer = ["-f", "wav"]
    else:
        demuxer = ["-f", "mov", "-enable_drefs", "0"]
    return ["-protocol_whitelist", "file", *demuxer, "-i", str(path)]


def _streams(probe, path):
    entries = ("stream=codec_type,codec_name,width,height,channels,sample_rate,start_pts,time_base,"
               "duration_ts,avg_frame_rate,nb_frames:stream_disposition=attached_pic")
    data, _ = probe("-v", "error", "-show_entries", entries, "-of", "json", *_input(path))
    return json.loads(data)["streams"]


def _first_stream(streams, kind, required=True):
    stream = next((item for item in streams if item["codec_type"] == kind
                   and not item.get("disposition", {}).get("attached_pic")), None)
    if required and stream is None:
        raise ValueError(f"Missing {kind} track.")
    return stream


def _duration(stream):
    try:
        value = Fraction(stream["time_base"]) * int(stream["duration_ts"])
        if int(stream.get("start_pts", 0)) != 0 or value <= 0:
            raise ValueError
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("Tracks must start at zero and have a known duration.") from exc
    return value


def _duration_matches(actual, expected):
    if abs(actual - expected) > Fraction(1, SAMPLE_RATE):
        raise ValueError("The WAV and the MP4 picture must have the same duration.")


def _measure(ffmpeg, path):
    _, raw = ffmpeg("-nostats", "-loglevel", "info", *_input(path), "-map", "0:a:0",
                    "-af", "ebur128=peak=true", "-f", "null", "-")
    log = raw.decode("utf-8", errors="replace")
    summary = log.rsplit("Summary:", 1)[-1]
    peak = re.search(r"\bPeak:\s*([-+\d.]+|-inf)\s*dBFS", summary)
    loudness = re.search(r"\bI:\s*([-+\d.]+)\s*LUFS", summary)
    if not peak or not loudness:
        raise ValueError("Could not measure AAC loudness and true peak.")
    hotspots = []
    for line in log.splitlines():
        timing = TIME_PATTERN.search(line)
        levels = LEVEL_PATTERN.search(line)
        if timing and levels:
            local = max(float(value) for value in levels[1].split())
            if local > PEAK_ACCEPTANCE:
                hotspots.append((float(timing[1]), local))
    return float(loudness[1]), float(peak[1]), hotspots


def _peak_correction(hotspots, peak):
    # Long or dense hotspots use a single conservative gain adjustment.
    if not 0 < len(hotspots) <= 48:
        return f"volume={-1.5 - peak:.4f}dB"
    terms = []
    for end, level in hotspots:
        envelope = f"clip(min((t-{end - .46:.6f})/.24,({end + .34:.6f}-t)/.24),0,1)"
        cut = level + (3.2 if level >= -.5 else 1.7)
        terms.append(f"{cut:.4f}*(1-cos(PI*{envelope}))/2")
    reduction = terms[0]
    for term in terms[1:]:
        reduction = f"max({reduction},{term})"
    return f"volume='pow(10,-({reduction})/20)':eval=frame"


def _pcm_window(ffmpeg, path, start, seconds):
    raw, _ = ffmpeg("-ss", f"{start:.6f}", *_input(path), "-map", "0:a:0",
                    "-t", f"{seconds:.6f}", "-af", "highpass=f=120", "-ac", "1",
                    "-ar", str(CORRELATION_RATE), "-f", "f32le", "-")
    values = array("f")
    values.frombytes(raw)
    if sys.byteorder == "big":
        values.byteswap()
    return values


def _correlate(reference, candidate):
    length = min(len(reference), len(candidate))
    if length < CORRELATION_RATE // 5:
        return None
    ref = reference[:length]
    test = candidate[:length]
    ref_energy = list(accumulate((x * x for x in ref), initial=0.0))
    test_energy = list(accumulate((x * x for x in test), initial=0.0))
    energy = math.sqrt(ref_energy[-1] * test_energy[-1])
    if not math.isfinite(energy) or energy < length * 1e-8:
        return None
    size = 1 << (2 * length - 1).bit_length()
    # Forward FFT of the conjugated cross-spectrum gives correlation in lag order.
    a = fft_complex([*ref, *([0.0] * (size - length))], size)
    b = fft_complex([*test, *([0.0] * (size - length))], size)
    scores = fft_complex([x * y.conjugate() for x, y in zip(a, b)], size)
    radius = min(CORRELATION_RATE // 2, length // 3)
    def normalized(lag):
        # Normalize over the overlapping samples. Otherwise periodic signals bias
        # the correlation toward smaller lags merely because they overlap more.
        a0, b0 = max(0, -lag), max(0, lag)
        overlap = length - abs(lag)
        power = (ref_energy[a0 + overlap] - ref_energy[a0]) * (test_energy[b0 + overlap] - test_energy[b0])
        return scores[lag % size].real / (size * math.sqrt(power)) if power > 0 else 0.0

    peaks = {lag: normalized(lag) for lag in range(-radius, radius + 1)}
    lag = max(peaks, key=peaks.get)
    score = peaks[lag]
    if score < .25 or any(abs(other - lag) > CORRELATION_RATE // 100 and value >= score - .002
                          for other, value in peaks.items()):
        return None  # Periodic or weak audio can have several plausible alignments.
    return abs(lag) * 1000.0 / CORRELATION_RATE


def _sync(ffmpeg, reference, candidate, duration, tolerance_ms):
    total = float(duration)
    seconds = min(2.0, total / 2 if total >= 1 else total)
    count = min(11, 3 + int(total / 12)) if total >= 1 else 1
    last = max(0.0, total - seconds)
    starts = [last * index / (count - 1) for index in range(count)] if count > 1 else [last / 2]
    offsets = []
    for start in starts:
        lag = _correlate(_pcm_window(ffmpeg, reference, start, seconds),
                         _pcm_window(ffmpeg, candidate, start, seconds))
        if lag is not None:
            if lag > tolerance_ms:
                raise ValueError(f"Soundtrack sync mismatch near {start:.2f}s ({lag:.1f} ms).")
            offsets.append(lag)
    if len(offsets) < max(1, math.ceil(count / 2)):
        raise ValueError("Soundtrack sync is inconclusive: too few comparable audio windows.")
    return SyncCheck(len(offsets), max(offsets))


def _video_records(output):
    return ["-map", "0:V:0", "-c:v", "copy", "-f", "framehash", "-hash", "sha256", str(output)]


def _audio_hash(output):
    return ["-map", "0:a:0", "-c:a", "copy", "-f", "hash", "-hash", "sha256", str(output)]


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def export_mp4(video: Path, wav: Path, destination: Path, *,
               is_cancelled: Callable[[], bool] = lambda: False,
               on_stage: Callable[[str], None] = lambda _stage: None) -> VideoExportResult:
    """Build a verified MP4 from an aligned complete WAV and MP4 picture."""
    _check_cancel(is_cancelled)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    if (video.suffix.lower(), wav.suffix.lower(), destination.suffix.lower()) != (".mp4", ".wav", ".mp4"):
        raise ValueError("Choose an MP4, a WAV and a new MP4 destination.")
    video, wav = video.resolve(strict=True), wav.resolve(strict=True)
    destination = destination.resolve()
    fingerprints = {path: SourceFingerprint.from_path(path) for path in (video, wav)}
    ffmpeg_bin, probe_bin = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg_bin or not probe_bin:
        raise ValueError("FFmpeg and ffprobe are required on PATH.")

    def ffmpeg(*args):
        return _run(ffmpeg_bin, ["-hide_banner", "-nostdin", "-loglevel", "error", "-n", *args], is_cancelled)

    def probe(*args):
        return _run(probe_bin, args, is_cancelled)

    streams = _streams(probe, video)
    picture = _first_stream(streams, "video")
    master = _first_stream(_streams(probe, wav), "audio")
    duration = _duration(picture)
    _duration_matches(_duration(master), duration)
    if master["codec_name"] not in ("pcm_s16le", "pcm_s24le") or master["channels"] not in (1, 2):
        raise ValueError("The WAV must contain mono or stereo PCM audio (16 or 24 bit).")
    frame_rate = Fraction(picture.get("avg_frame_rate", "0/1").replace("0/0", "0/1"))
    output_channels = master["channels"]
    original_audio = _first_stream(streams, "audio", required=False)
    source_sync = None
    if original_audio is not None:
        on_stage("source_sync")
        source_sync = _sync(ffmpeg, video, wav, duration, min(50.0, float(1000 / frame_rate)) if frame_rate else 40.0)

    with tempfile.TemporaryDirectory(prefix=".oar-mp4-", dir=destination.parent) as folder:
        work = Path(folder)
        encoded = work / "audio.m4a"
        gain_filter = None
        on_stage("aac")
        for attempt in range(1, 4):
            filters = ("-af", gain_filter) if gain_filter else ()
            ffmpeg(*_input(wav), "-map", "0:a:0", *filters, "-ar", str(SAMPLE_RATE), "-c:a", "aac",
                   "-b:a", "384k" if output_channels == 2 else "192k", "-movie_timescale", str(SAMPLE_RATE), str(encoded))
            loudness, peak, hotspots = _measure(ffmpeg, encoded)
            if peak <= PEAK_ACCEPTANCE:
                break
            encoded.unlink()
            if attempt == 1:
                gain_filter = _peak_correction(hotspots, peak)
            else:
                # Re-encode from the WAV, adding margin if the previous local correction was insufficient.
                gain_filter += f",volume={-1.6 - peak:.4f}dB"
        else:
            raise ValueError("AAC did not meet the true-peak ceiling of -1 dBTP.")

        on_stage("mux")
        candidate = work / "verified.mp4"
        before, after = work / "source.frames", work / "export.frames"
        timescale = Fraction(picture["time_base"]).denominator
        ffmpeg(*_input(video), *_input(encoded), "-map", "0:V:0", "-map", "1:a:0", "-c", "copy",
               "-video_track_timescale", str(timescale), "-movie_timescale", str(SAMPLE_RATE), str(candidate),
               *_video_records(before))
        output_streams = _streams(probe, candidate)
        result_picture = _first_stream(output_streams, "video")
        result_audio = _first_stream(output_streams, "audio")
        if (len(output_streams) != 2 or result_audio["codec_name"] != "aac"
                or result_audio["channels"] != output_channels or int(result_audio["sample_rate"]) != SAMPLE_RATE):
            raise ValueError("The output must contain one copied picture track and one AAC track.")
        _duration_matches(_duration(result_audio), duration)
        if _duration(result_picture) != duration:
            raise ValueError("The picture duration changed during MP4 export.")
        on_stage("verify")
        audio_record = work / "export.audio.sha256"
        ffmpeg(*_input(candidate), *_video_records(after), *_audio_hash(audio_record))
        if _digest(before) != _digest(after):
            raise ValueError("Picture packets or their timing changed during MP4 export.")
        encoded_hash, _ = ffmpeg(*_input(encoded), *_audio_hash("-"))
        if encoded_hash.strip() != audio_record.read_bytes().strip():
            raise ValueError("AAC packet data changed during MP4 export.")
        output_sync = _sync(ffmpeg, wav, candidate, duration, 2.0)
        video_frames = int(result_picture["nb_frames"])
        for path, fingerprint in fingerprints.items():
            if SourceFingerprint.from_path(path) != fingerprint:
                raise ValueError("An input changed during MP4 export.")
        _check_cancel(is_cancelled)
        _publish_without_overwrite(candidate, destination, [], [candidate])
    return VideoExportResult(video_frames, loudness, peak, attempt, source_sync, output_sync)
