"""Tests for chunked WAV probing, block reading, and stereo L/R splitting."""

from __future__ import annotations

from array import array
from contextlib import ExitStack
import gc
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from unittest import mock
import wave

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

AUDIO_PY = REPO_ROOT / "audio.py"
TEST_OUTPUT_ROOT = REPO_ROOT / "test-output" / "p1-tests"

from oar.audio_io import (  # noqa: E402
    DEFAULT_BLOCK_FRAMES,
    AudioBlock,
    probe,
    read_blocks,
    split_wav,
)
from oar.timeline import AudioInfo, SampleSpan  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_wav_pcm(path: Path, block_frames: int = 65536) -> tuple[tuple[int, int, int, int], str]:
    """Return ((channels, sampwidth, rate, nframes), sha256_hex_of_pcm)."""
    digest = hashlib.sha256()
    with wave.open(str(path), "rb") as wav:
        meta = (
            wav.getnchannels(),
            wav.getsampwidth(),
            wav.getframerate(),
            wav.getnframes(),
        )
        remaining = meta[3]
        while remaining > 0:
            to_read = min(block_frames, remaining)
            chunk = wav.readframes(to_read)
            if not chunk:
                break
            digest.update(chunk)
            remaining -= len(chunk) // (meta[0] * meta[1])
    return meta, digest.hexdigest()


def _to_le_pcm16(samples: array) -> bytes:
    out = array("h", samples)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def _from_le_pcm16(data: bytes) -> array:
    samples = array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def _make_deterministic_stereo_samples(frames: int) -> tuple[array, array, bytes]:
    """Build deterministic L and R 16-bit PCM arrays with extremes and distinct patterns."""
    left = array("h")
    right = array("h")
    extremes_l = (-32768, 32767, 0, -1, 1, -16384, 16383, -32767)
    extremes_r = (32767, -32768, 1, 0, -1, 12345, -23456, 32766)
    for i in range(frames):
        if i < len(extremes_l):
            lv = extremes_l[i]
            rv = extremes_r[i]
        elif i == frames - 1:
            lv = -32768
            rv = 32767
        else:
            # Distinct prime-stride saw/triangle patterns so L and R never alias.
            lv = ((i * 257 + 13) % 65536) - 32768
            rv = (32767 - ((i * 521 + 97) % 65536))
        left.append(lv)
        right.append(rv)

    interleaved = array("h")
    interleaved.extend(val for pair in zip(left, right) for val in pair)
    return left, right, _to_le_pcm16(interleaved)


def _make_deterministic_mono_samples(frames: int) -> tuple[array, bytes]:
    samples = array("h")
    extremes = (-32768, 32767, 0, -1, 1)
    for i in range(frames):
        if i < len(extremes):
            val = extremes[i]
        elif i == frames - 1:
            val = 32767
        else:
            val = ((i * 389 + 29) % 65536) - 32768
        samples.append(val)
    return samples, _to_le_pcm16(samples)


def _write_pcm_wav(
    path: Path,
    pcm_bytes: bytes,
    *,
    channels: int,
    rate_hz: int = 44100,
    sampwidth: int = 2,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sampwidth)
        wav.setframerate(rate_hz)
        wav.writeframes(pcm_bytes)
    return path


def _write_repeating_stereo_wav(
    path: Path,
    total_frames: int,
    *,
    rate_hz: int = 48000,
    pattern_frames: int = 4096,
) -> tuple[str, str, tuple[int, int], tuple[int, int]]:
    """Stream-write a large deterministic stereo WAV without holding it all in RAM.

    Returns (expected_l_pcm_sha256, expected_r_pcm_sha256, first_lr, last_lr).
    """
    pat_l, pat_r, pat_interleaved = _make_deterministic_stereo_samples(pattern_frames)
    pat_l_bytes = _to_le_pcm16(pat_l)
    pat_r_bytes = _to_le_pcm16(pat_r)

    hash_l = hashlib.sha256()
    hash_r = hashlib.sha256()

    full_reps, rem = divmod(total_frames, pattern_frames)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate_hz)
        for _ in range(full_reps):
            wav.writeframes(pat_interleaved)
            hash_l.update(pat_l_bytes)
            hash_r.update(pat_r_bytes)
        if rem:
            wav.writeframes(pat_interleaved[: rem * 4])
            hash_l.update(pat_l_bytes[: rem * 2])
            hash_r.update(pat_r_bytes[: rem * 2])

    first_lr = (pat_l[0], pat_r[0])
    last_idx = (total_frames - 1) % pattern_frames
    last_lr = (pat_l[last_idx], pat_r[last_idx])
    return hash_l.hexdigest(), hash_r.hexdigest(), first_lr, last_lr


_CONFORM_DIR = tempfile.TemporaryDirectory(prefix="oar-conform-")


def tearDownModule() -> None:
    _CONFORM_DIR.cleanup()


def _run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(AUDIO_PY), *(str(a) for a in args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "OAR_CONFORM_DIR": _CONFORM_DIR.name},
    )


def _list_leftover_tmp_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return [
        p
        for p in directory.iterdir()
        if p.suffix == ".tmp" or ".tmp" in p.name or p.name.startswith(".")
    ]


class _TempDirTestCase(unittest.TestCase):
    """Base test case storing temporary artifacts neatly under test-output/p1-tests/."""

    def setUp(self) -> None:
        TEST_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.workdir = Path(
            tempfile.mkdtemp(prefix=f"{self._testMethodName}-", dir=TEST_OUTPUT_ROOT)
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


class TestBitExactStereoSplit(_TempDirTestCase):
    """Contract types, bit-exact non-multiple-of-block stereo split via API and CLI."""

    def test_contract_types_and_defaults(self) -> None:
        self.assertIsInstance(DEFAULT_BLOCK_FRAMES, int)
        self.assertEqual(DEFAULT_BLOCK_FRAMES, 65536)

        mono_info = AudioInfo(
            path=Path("mono.wav"), rate_hz=16000, channels=1, frames=8000
        )
        self.assertEqual(mono_info.sample_width, 2)
        self.assertAlmostEqual(mono_info.duration_s, 0.5)
        self.assertEqual(tuple(mono_info.channel_names), ("mono",))

        stereo_info = AudioInfo(
            path=Path("stereo.wav"), rate_hz=48000, channels=2, frames=96000
        )
        self.assertAlmostEqual(stereo_info.duration_s, 2.0)
        self.assertEqual(tuple(stereo_info.channel_names), ("L", "R"))

        span = SampleSpan(10, 45)
        self.assertEqual(span.frames, 35)
        span.validate_for(100)

        left, right, interleaved = _make_deterministic_stereo_samples(17)
        block = AudioBlock(
            start_frame=0,
            frames=17,
            channels=2,
            rate_hz=44100,
            pcm16=interleaved,
        )
        deint = block.deinterleave_pcm16()
        self.assertEqual(len(deint), 2)
        self.assertEqual(bytes(deint[0]), _to_le_pcm16(left))
        self.assertEqual(bytes(deint[1]), _to_le_pcm16(right))

    def test_stereo_split_non_multiple_of_block_api_and_cli(self) -> None:
        block_frames = 1024
        frames = block_frames * 3 + 317  # 3389 frames (non-multiple of block_frames)
        rate_hz = 44100
        left, right, interleaved = _make_deterministic_stereo_samples(frames)
        expected_l_bytes = _to_le_pcm16(left)
        expected_r_bytes = _to_le_pcm16(right)
        expected_l_sha = hashlib.sha256(expected_l_bytes).hexdigest()
        expected_r_sha = hashlib.sha256(expected_r_bytes).hexdigest()

        source = _write_pcm_wav(
            self.workdir / "source_stereo.wav",
            interleaved,
            channels=2,
            rate_hz=rate_hz,
        )
        source_sha_before = _sha256_file(source)

        # Verify probe metadata.
        info = probe(source)
        self.assertEqual(info.rate_hz, rate_hz)
        self.assertEqual(info.channels, 2)
        self.assertEqual(info.frames, frames)
        self.assertEqual(info.sample_width, 2)
        self.assertAlmostEqual(info.duration_s, frames / rate_hz)
        self.assertEqual(tuple(info.channel_names), ("L", "R"))

        # 1) API split_wav with non-multiple block_frames
        api_out = self.workdir / "api-split"
        l_path, r_path = split_wav(source, api_out, block_frames=block_frames)
        self.assertEqual(l_path, api_out / "L.wav")
        self.assertEqual(r_path, api_out / "R.wav")

        # 2) CLI split
        cli_out = self.workdir / "cli-split"
        proc = _run_cli("split", source, cli_out)
        self.assertEqual(proc.returncode, 0, msg=f"CLI failed: {proc.stderr}")

        for label, out_dir in (("api", api_out), ("cli", cli_out)):
            with self.subTest(mode=label):
                self.assertEqual(_list_leftover_tmp_files(out_dir), [])
                for name, expected_arr, expected_bytes, expected_sha in (
                    ("L.wav", left, expected_l_bytes, expected_l_sha),
                    ("R.wav", right, expected_r_bytes, expected_r_sha),
                ):
                    channel_path = out_dir / name
                    self.assertTrue(channel_path.is_file(), f"Missing {channel_path}")
                    with wave.open(str(channel_path), "rb") as wav:
                        self.assertEqual(wav.getnchannels(), 1)
                        self.assertEqual(wav.getsampwidth(), 2)
                        self.assertEqual(wav.getframerate(), rate_hz)
                        self.assertEqual(wav.getnframes(), frames)
                        pcm = wav.readframes(frames)
                    self.assertEqual(pcm, expected_bytes)
                    self.assertEqual(hashlib.sha256(pcm).hexdigest(), expected_sha)
                    decoded = _from_le_pcm16(pcm)
                    self.assertEqual(decoded[0], expected_arr[0])
                    self.assertEqual(decoded[-1], expected_arr[-1])

        self.assertEqual(_sha256_file(source), source_sha_before)


class TestReadBlocksAndSpans(_TempDirTestCase):
    """Mono & stereo read_blocks contiguity, partial final block, and SampleSpan slicing."""

    def test_read_blocks_mono_full_and_partial_span(self) -> None:
        block_frames = 1024
        frames = block_frames * 2 + 173  # 2221 frames
        rate_hz = 16000
        samples, pcm_bytes = _make_deterministic_mono_samples(frames)
        source = _write_pcm_wav(
            self.workdir / "mono.wav", pcm_bytes, channels=1, rate_hz=rate_hz
        )

        blocks = list(read_blocks(source, block_frames=block_frames))
        self.assertEqual([b.frames for b in blocks], [1024, 1024, 173])
        self.assertEqual([b.start_frame for b in blocks], [0, 1024, 2048])
        for b in blocks:
            self.assertLessEqual(b.frames, block_frames)
            self.assertEqual(b.channels, 1)
            self.assertEqual(b.rate_hz, rate_hz)
            deint = b.deinterleave_pcm16()
            self.assertEqual(len(deint), 1)
            self.assertEqual(bytes(deint[0]), b.pcm16)

        self.assertEqual(b"".join(b.pcm16 for b in blocks), pcm_bytes)

        # Partial unaligned span
        span = SampleSpan(311, 2099)
        span_blocks = list(read_blocks(source, span=span, block_frames=512))
        self.assertEqual(span_blocks[0].start_frame, 311)
        expected_cursor = 311
        for b in span_blocks:
            self.assertEqual(b.start_frame, expected_cursor)
            self.assertLessEqual(b.frames, 512)
            expected_cursor += b.frames
        self.assertEqual(expected_cursor, 2099)
        self.assertEqual(
            b"".join(b.pcm16 for b in span_blocks),
            pcm_bytes[311 * 2 : 2099 * 2],
        )

        # Short span smaller than one block
        short_span = SampleSpan(50, 95)
        short_blocks = list(read_blocks(source, span=short_span, block_frames=512))
        self.assertEqual(len(short_blocks), 1)
        self.assertEqual(short_blocks[0].start_frame, 50)
        self.assertEqual(short_blocks[0].frames, 45)
        self.assertEqual(short_blocks[0].pcm16, pcm_bytes[50 * 2 : 95 * 2])

    def test_read_blocks_stereo_full_and_partial_span(self) -> None:
        block_frames = 1024
        frames = block_frames * 3 + 317  # 3389 frames
        rate_hz = 48000
        left, right, interleaved = _make_deterministic_stereo_samples(frames)
        source = _write_pcm_wav(
            self.workdir / "stereo.wav", interleaved, channels=2, rate_hz=rate_hz
        )

        blocks = list(read_blocks(source, block_frames=block_frames))
        self.assertEqual([b.frames for b in blocks], [1024, 1024, 1024, 317])
        self.assertEqual([b.start_frame for b in blocks], [0, 1024, 2048, 3072])
        self.assertEqual(b"".join(b.pcm16 for b in blocks), interleaved)

        reconstructed_l = b"".join(bytes(b.deinterleave_pcm16()[0]) for b in blocks)
        reconstructed_r = b"".join(bytes(b.deinterleave_pcm16()[1]) for b in blocks)
        self.assertEqual(reconstructed_l, _to_le_pcm16(left))
        self.assertEqual(reconstructed_r, _to_le_pcm16(right))

        # Unaligned sub-span crossing multiple block boundaries
        span = SampleSpan(777, 3201)
        span_blocks = list(read_blocks(source, span=span, block_frames=500))
        expected_cursor = 777
        for b in span_blocks:
            self.assertEqual(b.start_frame, expected_cursor)
            self.assertLessEqual(b.frames, 500)
            self.assertEqual(b.channels, 2)
            expected_cursor += b.frames
        self.assertEqual(expected_cursor, 3201)
        self.assertEqual(
            b"".join(b.pcm16 for b in span_blocks),
            interleaved[777 * 4 : 3201 * 4],
        )

    def test_invalid_spans_and_block_frames_rejected(self) -> None:
        frames = 1000
        _, pcm_bytes = _make_deterministic_mono_samples(frames)
        source = _write_pcm_wav(self.workdir / "mono_span.wav", pcm_bytes, channels=1)

        for bad_start, bad_end in ((-1, 10), (200, 100), (True, 10), (0, False)):
            with self.subTest(bad_ctor=(bad_start, bad_end)):
                with self.assertRaises(ValueError):
                    SampleSpan(bad_start, bad_end)

        out_of_range_spans = (
            SampleSpan(0, frames + 1),
            SampleSpan(frames, frames + 10),
        )
        for bad_span in out_of_range_spans:
            with self.subTest(span=bad_span):
                with self.assertRaises(ValueError):
                    bad_span.validate_for(frames)
                with self.assertRaises(ValueError):
                    list(read_blocks(source, span=bad_span, block_frames=256))

        for bad_block_size in (0, -1, -1024, True, False):
            with self.subTest(block_frames=bad_block_size):
                with self.assertRaises(ValueError):
                    list(read_blocks(source, block_frames=bad_block_size))


class TestBoundedReadsAndMemory(_TempDirTestCase):
    """Observe bounded wave.Wave_read.readframes calls and bounded peak memory."""

    def test_bounded_readframes_on_multiblock_wav(self) -> None:
        # > 5 blocks at DEFAULT_BLOCK_FRAMES (~1.32 MB stereo WAV)
        frames = DEFAULT_BLOCK_FRAMES * 5 + 1234
        rate_hz = 48000
        source = self.workdir / "multiblock.wav"
        expected_l_sha, expected_r_sha, first_lr, last_lr = _write_repeating_stereo_wav(
            source, frames, rate_hz=rate_hz
        )
        source_sha_before = _sha256_file(source)

        orig_readframes = wave.Wave_read.readframes

        # 1) Explicit smaller block_frames=4096
        small_block = 4096
        small_calls: list[int] = []

        def spy_small(wav_self: wave.Wave_read, nframes: int) -> bytes:
            small_calls.append(nframes)
            return orig_readframes(wav_self, nframes)

        out_small = self.workdir / "split-4096"
        with mock.patch.object(wave.Wave_read, "readframes", spy_small):
            l_small, r_small = split_wav(source, out_small, block_frames=small_block)

        self.assertGreater(len(small_calls), 50)
        self.assertTrue(
            all(0 < n <= small_block for n in small_calls),
            f"Found readframes call exceeding {small_block}: max={max(small_calls)}",
        )
        meta_l, sha_l = _sha256_wav_pcm(l_small)
        meta_r, sha_r = _sha256_wav_pcm(r_small)
        self.assertEqual(meta_l, (1, 2, rate_hz, frames))
        self.assertEqual(meta_r, (1, 2, rate_hz, frames))
        self.assertEqual(sha_l, expected_l_sha)
        self.assertEqual(sha_r, expected_r_sha)

        # 2) Default block_frames (DEFAULT_BLOCK_FRAMES)
        default_calls: list[int] = []

        def spy_default(wav_self: wave.Wave_read, nframes: int) -> bytes:
            default_calls.append(nframes)
            return orig_readframes(wav_self, nframes)

        out_default = self.workdir / "split-default"
        with mock.patch.object(wave.Wave_read, "readframes", spy_default):
            l_def, r_def = split_wav(source, out_default)

        self.assertGreaterEqual(len(default_calls), 6)
        self.assertTrue(
            all(0 < n <= DEFAULT_BLOCK_FRAMES for n in default_calls),
            f"Found readframes call exceeding {DEFAULT_BLOCK_FRAMES}: max={max(default_calls)}",
        )
        self.assertEqual(_sha256_wav_pcm(l_def)[1], expected_l_sha)
        self.assertEqual(_sha256_wav_pcm(r_def)[1], expected_r_sha)

        # 3) CLI split on the same >5-block stereo WAV
        out_cli = self.workdir / "split-cli"
        proc = _run_cli("split", source, out_cli)
        self.assertEqual(proc.returncode, 0, msg=f"CLI failed: {proc.stderr}")
        self.assertEqual(_sha256_wav_pcm(out_cli / "L.wav")[1], expected_l_sha)
        self.assertEqual(_sha256_wav_pcm(out_cli / "R.wav")[1], expected_r_sha)

        # Verify first and last frames match expected
        for channel_idx, path in ((0, out_cli / "L.wav"), (1, out_cli / "R.wav")):
            with wave.open(str(path), "rb") as wav:
                first_sample = _from_le_pcm16(wav.readframes(1))[0]
                wav.setpos(frames - 1)
                last_sample = _from_le_pcm16(wav.readframes(1))[0]
            self.assertEqual(first_sample, first_lr[channel_idx])
            self.assertEqual(last_sample, last_lr[channel_idx])

        self.assertEqual(_sha256_file(source), source_sha_before)

    def test_peak_memory_bounded_on_large_20mb_stereo_wav(self) -> None:
        # 5,243,197 frames * 4 bytes = ~20.0 MiB stereo 16-bit PCM (> 80 blocks)
        frames = 5 * 1024 * 1024 + 317
        rate_hz = 48000
        source = self.workdir / "large_20mb.wav"
        expected_l_sha, expected_r_sha, first_lr, last_lr = _write_repeating_stereo_wav(
            source, frames, rate_hz=rate_hz
        )
        self.assertGreater(source.stat().st_size, 20 * 1024 * 1024)

        out_dir = self.workdir / "large-split"
        gc.collect()
        tracemalloc.start()
        try:
            l_path, r_path = split_wav(
                source, out_dir, block_frames=DEFAULT_BLOCK_FRAMES
            )
            _current, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        # Peak Python allocation must stay well below 5 MiB for a >20 MiB WAV.
        max_allowed_bytes = 5 * 1024 * 1024
        self.assertLess(
            peak_bytes,
            max_allowed_bytes,
            f"Peak tracemalloc was {peak_bytes / (1024 * 1024):.2f} MiB, expected < 5.00 MiB",
        )

        meta_l, sha_l = _sha256_wav_pcm(l_path)
        meta_r, sha_r = _sha256_wav_pcm(r_path)
        self.assertEqual(meta_l, (1, 2, rate_hz, frames))
        self.assertEqual(meta_r, (1, 2, rate_hz, frames))
        self.assertEqual(sha_l, expected_l_sha)
        self.assertEqual(sha_r, expected_r_sha)

        with wave.open(str(l_path), "rb") as wl, wave.open(str(r_path), "rb") as wr:
            self.assertEqual(_from_le_pcm16(wl.readframes(1))[0], first_lr[0])
            self.assertEqual(_from_le_pcm16(wr.readframes(1))[0], first_lr[1])
            wl.setpos(frames - 1)
            wr.setpos(frames - 1)
            self.assertEqual(_from_le_pcm16(wl.readframes(1))[0], last_lr[0])
            self.assertEqual(_from_le_pcm16(wr.readframes(1))[0], last_lr[1])


class TestUnicodeAndSpacePaths(_TempDirTestCase):
    """Unicode and whitespace paths for both API split_wav and CLI audio.py split."""

    def test_unicode_and_spaces_api_and_cli(self) -> None:
        frames = 2500
        rate_hz = 22050
        left, right, interleaved = _make_deterministic_stereo_samples(frames)
        expected_l_bytes = _to_le_pcm16(left)
        expected_r_bytes = _to_le_pcm16(right)

        src_dir = self.workdir / "áudio estéreo — teste 🎵"
        source = _write_pcm_wav(
            src_dir / "entrada com espaço.wav",
            interleaved,
            channels=2,
            rate_hz=rate_hz,
        )
        source_sha_before = _sha256_file(source)

        out_api = self.workdir / "saída canais çãõ api"
        l_api, r_api = split_wav(source, out_api, block_frames=1024)
        self.assertEqual(l_api, out_api / "L.wav")
        self.assertEqual(r_api, out_api / "R.wav")

        out_cli = self.workdir / "saída canais çãõ cli"
        proc = _run_cli("split", source, out_cli)
        self.assertEqual(proc.returncode, 0, msg=f"CLI failed on Unicode path: {proc.stderr}")

        for out_dir in (out_api, out_cli):
            with wave.open(str(out_dir / "L.wav"), "rb") as wl:
                self.assertEqual(wl.readframes(frames), expected_l_bytes)
            with wave.open(str(out_dir / "R.wav"), "rb") as wr:
                self.assertEqual(wr.readframes(frames), expected_r_bytes)

        self.assertEqual(_sha256_file(source), source_sha_before)


class TestErrorCasesAndPreservation(_TempDirTestCase):
    """Truncated WAV, invalid inputs, destination collisions, mid-write/mid-publish rollback."""

    def test_truncated_wav_rejected_and_cleaned_up(self) -> None:
        declared_frames = 5000
        rate_hz = 16000
        _, _, interleaved = _make_deterministic_stereo_samples(declared_frames)
        truncated = _write_pcm_wav(
            self.workdir / "truncated.wav",
            interleaved,
            channels=2,
            rate_hz=rate_hz,
        )
        # Truncate mid-data: keep header + 2.5 blocks (at block_frames=1024 -> 2560 frames).
        full_size = truncated.stat().st_size
        header_size = full_size - len(interleaved)
        truncated_bytes = truncated.read_bytes()[: header_size + 2560 * 4]
        truncated.write_bytes(truncated_bytes)
        source_sha_before = _sha256_file(truncated)

        # read_blocks must fail when data ends before header-declared frames
        with self.assertRaises((ValueError, EOFError, OSError)):
            list(read_blocks(truncated, block_frames=1024))

        # split_wav must fail and leave no outputs or .tmp files
        api_out = self.workdir / "trunc-api-out"
        with self.assertRaises((ValueError, EOFError, OSError)):
            split_wav(truncated, api_out, block_frames=1024)
        self.assertFalse((api_out / "L.wav").exists())
        self.assertFalse((api_out / "R.wav").exists())
        self.assertEqual(_list_leftover_tmp_files(api_out), [])

        # CLI split must exit 1 and leave no outputs or .tmp files
        cli_out = self.workdir / "trunc-cli-out"
        proc = _run_cli("split", truncated, cli_out)
        self.assertEqual(proc.returncode, 1)
        self.assertFalse((cli_out / "L.wav").exists())
        self.assertFalse((cli_out / "R.wav").exists())
        self.assertEqual(_list_leftover_tmp_files(cli_out), [])

        self.assertEqual(_sha256_file(truncated), source_sha_before)

    def test_invalid_inputs_rejected(self) -> None:
        # 1) Mono 16-bit WAV: valid for probe/read_blocks, rejected by split
        _, mono_pcm = _make_deterministic_mono_samples(512)
        mono_wav = _write_pcm_wav(self.workdir / "mono.wav", mono_pcm, channels=1)
        self.assertEqual(probe(mono_wav).channels, 1)
        with self.assertRaises(ValueError):
            split_wav(mono_wav, self.workdir / "mono-split-api")
        self.assertFalse((self.workdir / "mono-split-api" / "L.wav").exists())
        proc = _run_cli("split", mono_wav, self.workdir / "mono-split-cli")
        self.assertEqual(proc.returncode, 1)

        # 2) 8-bit stereo WAV
        wav_8bit = _write_pcm_wav(
            self.workdir / "stereo_8bit.wav", bytes([128] * 400), channels=2, sampwidth=1
        )
        # 4) Empty (0-frame) stereo 16-bit WAV
        wav_empty = _write_pcm_wav(
            self.workdir / "empty.wav", b"", channels=2, sampwidth=2
        )
        # 5) Non-WAV garbage file
        garbage = self.workdir / "not_a_wav.wav"
        garbage.write_bytes(b"THIS IS NOT A RIFF WAVE FILE 1234567890")

        for label, bad_path in (
            ("8-bit", wav_8bit),
            ("empty-0-frames", wav_empty),
            ("garbage", garbage),
        ):
            with self.subTest(kind=label):
                with self.assertRaises((ValueError, wave.Error, EOFError, OSError)):
                    probe(bad_path)
                with self.assertRaises((ValueError, wave.Error, EOFError, OSError)):
                    list(read_blocks(bad_path, block_frames=256))
                out_api = self.workdir / f"bad-{label}-api"
                with self.assertRaises((ValueError, wave.Error, EOFError, OSError)):
                    split_wav(bad_path, out_api, block_frames=256)
                self.assertFalse((out_api / "L.wav").exists())
                self.assertFalse((out_api / "R.wav").exists())
                self.assertEqual(_list_leftover_tmp_files(out_api), [])

                out_cli = self.workdir / f"bad-{label}-cli"
                before = _sha256_file(bad_path)
                proc = _run_cli("split", bad_path, out_cli)
                self.assertEqual(_sha256_file(bad_path), before)
                self.assertEqual(_list_leftover_tmp_files(out_cli), [])
                # The CLI converts 8-bit WAV into a working copy through FFmpeg.
                cli_accepts = label == "8-bit" and HAS_FFMPEG
                if cli_accepts:
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertTrue((out_cli / "L.wav").exists())
                    self.assertTrue((out_cli / "R.wav").exists())
                    continue
                self.assertEqual(proc.returncode, 1)
                self.assertFalse((out_cli / "L.wav").exists())
                self.assertFalse((out_cli / "R.wav").exists())

    def test_high_bit_depth_split_is_bit_exact(self) -> None:
        for width in (3, 4):
            with self.subTest(width=width):
                frames = 1500
                left = [((i * 7919) % (1 << (8 * width - 1))) - (1 << (8 * width - 2)) for i in range(frames)]
                right = [-(v // 3) - 5 for v in left]
                raw = b"".join(l.to_bytes(width, "little", signed=True) + r.to_bytes(width, "little", signed=True)
                               for l, r in zip(left, right))
                source = _write_pcm_wav(self.workdir / f"stereo{width}.wav", raw, channels=2, sampwidth=width)
                before = _sha256_file(source)
                info = probe(source)
                self.assertEqual(info.sample_width, width)
                for kind in ("api", "cli"):
                    out = self.workdir / f"split{width}-{kind}"
                    if kind == "api":
                        split_wav(source, out, block_frames=256)
                    else:
                        proc = _run_cli("split", source, out)
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                    for name, values in (("L.wav", left), ("R.wav", right)):
                        with wave.open(str(out / name), "rb") as wav:
                            self.assertEqual((wav.getnchannels(), wav.getsampwidth()), (1, width))
                            data = wav.readframes(wav.getnframes())
                        self.assertEqual(data, b"".join(v.to_bytes(width, "little", signed=True) for v in values))
                self.assertEqual(_sha256_file(source), before)

    def test_destination_collision_single_existing_file_preserved(self) -> None:
        _, _, interleaved = _make_deterministic_stereo_samples(2500)
        source = _write_pcm_wav(self.workdir / "src.wav", interleaved, channels=2)
        source_sha_before = _sha256_file(source)

        for existing_name, other_name in (("L.wav", "R.wav"), ("R.wav", "L.wav")):
            sentinel = f"SENTINEL-{existing_name}-MUST-BE-PRESERVED".encode("ascii")
            sentinel_sha = hashlib.sha256(sentinel).hexdigest()

            # API collision
            out_api = self.workdir / f"collision-api-{existing_name}"
            out_api.mkdir()
            existing_api = out_api / existing_name
            existing_api.write_bytes(sentinel)

            with self.subTest(mode="api", existing=existing_name):
                with self.assertRaises((FileExistsError, OSError, ValueError)):
                    split_wav(source, out_api, block_frames=1024)
                self.assertEqual(existing_api.read_bytes(), sentinel)
                self.assertEqual(_sha256_file(existing_api), sentinel_sha)
                self.assertFalse((out_api / other_name).exists())
                self.assertEqual(_list_leftover_tmp_files(out_api), [])

            # CLI collision
            out_cli = self.workdir / f"collision-cli-{existing_name}"
            out_cli.mkdir()
            existing_cli = out_cli / existing_name
            existing_cli.write_bytes(sentinel)

            with self.subTest(mode="cli", existing=existing_name):
                proc = _run_cli("split", source, out_cli)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(existing_cli.read_bytes(), sentinel)
                self.assertEqual(_sha256_file(existing_cli), sentinel_sha)
                self.assertFalse((out_cli / other_name).exists())
                self.assertEqual(_list_leftover_tmp_files(out_cli), [])

        self.assertEqual(_sha256_file(source), source_sha_before)

    def test_failure_mid_write_leaves_no_partial_or_tmp_files(self) -> None:
        _, _, interleaved = _make_deterministic_stereo_samples(1024 * 3 + 100)
        source = _write_pcm_wav(self.workdir / "src_midwrite.wav", interleaved, channels=2)
        source_sha_before = _sha256_file(source)
        out_dir = self.workdir / "midwrite-out"

        orig_writeframesraw = wave.Wave_write.writeframesraw
        write_calls = 0

        def fail_after_first_block(wav_self: wave.Wave_write, data: bytes):
            nonlocal write_calls
            write_calls += 1
            # First block writes L and R (2 calls); fail on the next write.
            if write_calls >= 3:
                raise OSError("simulated disk full mid-write")
            return orig_writeframesraw(wav_self, data)

        with mock.patch.object(
            wave.Wave_write, "writeframesraw", fail_after_first_block
        ):
            with self.assertRaises(OSError):
                split_wav(source, out_dir, block_frames=1024)

        self.assertGreaterEqual(write_calls, 3)
        self.assertFalse((out_dir / "L.wav").exists())
        self.assertFalse((out_dir / "R.wav").exists())
        self.assertEqual(_list_leftover_tmp_files(out_dir), [])
        self.assertEqual(_sha256_file(source), source_sha_before)

    def test_failure_mid_publish_rolls_back_l_wav(self) -> None:
        _, _, interleaved = _make_deterministic_stereo_samples(2500)
        source = _write_pcm_wav(self.workdir / "src_midpub.wav", interleaved, channels=2)
        source_sha_before = _sha256_file(source)
        out_dir = self.workdir / "midpub-out"

        orig_link = os.link
        orig_rename = os.rename
        orig_replace = os.replace
        published_l = False

        def wrap_publish(orig):
            def wrapper(src, dst, *args, **kwargs):
                nonlocal published_l
                dst_path = Path(dst)
                if dst_path.name == "R.wav" and dst_path.parent == out_dir:
                    raise OSError("simulated publish failure on R.wav")
                res = orig(src, dst, *args, **kwargs)
                if dst_path.name == "L.wav" and dst_path.parent == out_dir:
                    published_l = True
                return res

            return wrapper

        with ExitStack() as stack:
            stack.enter_context(mock.patch("os.link", side_effect=wrap_publish(orig_link)))
            stack.enter_context(mock.patch("os.rename", side_effect=wrap_publish(orig_rename)))
            stack.enter_context(mock.patch("os.replace", side_effect=wrap_publish(orig_replace)))
            with self.assertRaises(OSError):
                split_wav(source, out_dir, block_frames=1024)

        self.assertTrue(published_l, "Expected L.wav to be published before R.wav failed")
        self.assertFalse((out_dir / "L.wav").exists(), "L.wav was not rolled back")
        self.assertFalse((out_dir / "R.wav").exists())
        self.assertEqual(_list_leftover_tmp_files(out_dir), [])
        self.assertEqual(_sha256_file(source), source_sha_before)

    def test_failure_mid_publish_r_collision_preserves_r_and_rolls_back_l(self) -> None:
        _, _, interleaved = _make_deterministic_stereo_samples(2500)
        source = _write_pcm_wav(self.workdir / "src_race.wav", interleaved, channels=2)
        source_sha_before = _sha256_file(source)
        out_dir = self.workdir / "midpub-race-out"

        sentinel_r = b"CONCURRENT-R-WAV-SENTINEL-BYTES"
        sentinel_r_sha = hashlib.sha256(sentinel_r).hexdigest()

        orig_link = os.link
        orig_rename = os.rename
        orig_replace = os.replace
        published_l = False

        def wrap_publish(orig, *, is_replace: bool = False):
            def wrapper(src, dst, *args, **kwargs):
                nonlocal published_l
                dst_path = Path(dst)
                if dst_path.name == "R.wav" and dst_path.parent == out_dir and dst_path.exists():
                    if is_replace:
                        raise FileExistsError(f"{dst_path} already exists")
                res = orig(src, dst, *args, **kwargs)
                if dst_path.name == "L.wav" and dst_path.parent == out_dir:
                    published_l = True
                    # Simulate a concurrent writer creating R.wav after L.wav was published.
                    (out_dir / "R.wav").write_bytes(sentinel_r)
                return res

            return wrapper

        with ExitStack() as stack:
            stack.enter_context(mock.patch("os.link", side_effect=wrap_publish(orig_link)))
            stack.enter_context(mock.patch("os.rename", side_effect=wrap_publish(orig_rename)))
            stack.enter_context(
                mock.patch(
                    "os.replace", side_effect=wrap_publish(orig_replace, is_replace=True)
                )
            )
            with self.assertRaises((FileExistsError, OSError)):
                split_wav(source, out_dir, block_frames=1024)

        self.assertTrue(published_l, "Expected L.wav to be published before R.wav collision")
        self.assertFalse((out_dir / "L.wav").exists(), "L.wav was not rolled back")
        self.assertEqual((out_dir / "R.wav").read_bytes(), sentinel_r)
        self.assertEqual(_sha256_file(out_dir / "R.wav"), sentinel_r_sha)
        self.assertEqual(_list_leftover_tmp_files(out_dir), [])
        self.assertEqual(_sha256_file(source), source_sha_before)


if __name__ == "__main__":
    unittest.main()
