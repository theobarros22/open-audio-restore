"""Tests for STFT overlap-add reconstruction, residual alignment, and render safety."""

from __future__ import annotations

from array import array
import hashlib
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

AUDIO_PY = REPO_ROOT / "audio.py"
TEST_OUTPUT_ROOT = REPO_ROOT / "test-output" / "p2-tests"

from oar.audio_io import probe  # noqa: E402
from oar.render import (  # noqa: E402
    RenderCancelled,
    RenderRequest,
    SpectralGainOp,
    render,
)
from oar.spectral import SourceFingerprint, StftConfig  # noqa: E402
from oar.timeline import FrequencyBand, SampleSpan  # noqa: E402


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _clamp_pcm16(value: float) -> int:
    rounded = round(value)
    if rounded > 32767:
        return 32767
    if rounded < -32768:
        return -32768
    return rounded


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


def _write_wav_channels(path: Path, rate_hz: int, channels_data: list[array]) -> Path:
    """Write mono or stereo 16-bit PCM WAV from per-channel signed int16 arrays."""
    channels = len(channels_data)
    if channels not in (1, 2):
        raise ValueError("Expected 1 or 2 channels.")
    frames = len(channels_data[0])
    for ch in channels_data:
        if len(ch) != frames:
            raise ValueError("Channel lengths must match.")

    if channels == 1:
        interleaved = array("h", channels_data[0])
    else:
        interleaved = array("h", [0]) * (frames * 2)
        interleaved[0::2] = channels_data[0]
        interleaved[1::2] = channels_data[1]

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate_hz)
        wav.writeframes(_to_le_pcm16(interleaved))
    return path


def _read_wav_channels(path: Path) -> tuple[int, int, int, list[array]]:
    """Read a 16-bit PCM WAV and return (rate_hz, channels, frames, [ch0, ...])."""
    with wave.open(str(path), "rb") as wav:
        rate_hz = wav.getframerate()
        channels = wav.getnchannels()
        frames = wav.getnframes()
        raw = wav.readframes(frames)
    interleaved = _from_le_pcm16(raw)
    if channels == 1:
        return rate_hz, channels, frames, [interleaved]
    return rate_hz, channels, frames, [interleaved[0::2], interleaved[1::2]]


def _tone_level_db(samples: array, rate_hz: int, freq_hz: float) -> float:
    """Measure DFT amplitude of a target frequency in dBFS over the signal interior."""
    n = len(samples)
    margin = min(n // 8, 1024)
    start = margin
    end = n - margin if n - margin > start else n
    count = end - start
    omega = 2.0 * math.pi * freq_hz / rate_hz
    re = 0.0
    im = 0.0
    for idx in range(start, end):
        angle = omega * idx
        val = float(samples[idx])
        re += val * math.cos(angle)
        im -= val * math.sin(angle)
    mag = (2.0 / (count * 32768.0)) * math.hypot(re, im)
    return 20.0 * math.log10(max(mag, 1e-12))


def _make_stereo_rich_signal(rate_hz: int, frames: int) -> list[array]:
    """Build deterministic stereo PCM16 arrays with tones and broadband content."""
    rng = random.Random(20261207)
    left = array("h")
    right = array("h")
    two_pi = 2.0 * math.pi / rate_hz
    for i in range(frames):
        lv = (
            9000.0 * math.sin(two_pi * 440.0 * i)
            + 4500.0 * math.sin(two_pi * 1760.0 * i + 0.4)
            + rng.uniform(-1200.0, 1200.0)
        )
        rv = (
            8000.0 * math.sin(two_pi * 660.0 * i + 0.9)
            + 5000.0 * math.sin(two_pi * 2400.0 * i)
            + rng.uniform(-1200.0, 1200.0)
        )
        left.append(_clamp_pcm16(lv))
        right.append(_clamp_pcm16(rv))
    return [left, right]


class ReconstructionTests(unittest.TestCase):
    """Tests for STFT overlap-add identity, edges, residual alignment, and safety."""

    def setUp(self) -> None:
        TEST_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="recon-", dir=TEST_OUTPUT_ROOT))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_unitary_mask_identity_empty_ops(self) -> None:
        rate_hz = 16000
        frames = 512 * 9 + 173
        orig_channels = _make_stereo_rich_signal(rate_hz, frames)
        src = _write_wav_channels(self.temp_dir / "source.wav", rate_hz, orig_channels)
        src_hash = _sha256_file(src)
        out_path = self.temp_dir / "treated_empty.wav"

        request = RenderRequest(
            source=src,
            operations=(),
            outputs=("treated",),
            output_paths={"treated": out_path},
        )
        result = render(request, return_samples=True)

        self.assertIsNotNone(result.treated_float)
        self.assertEqual(len(result.treated_float), 2)
        max_norm_err = 0.0
        for c in range(2):
            self.assertEqual(len(result.treated_float[c]), frames)
            for i in range(frames):
                err = abs(result.treated_float[c][i] - orig_channels[c][i]) / 32768.0
                if err > max_norm_err:
                    max_norm_err = err
        self.assertLess(max_norm_err, 1e-5)

        out_rate, out_ch, out_frames, out_channels = _read_wav_channels(out_path)
        self.assertEqual((out_rate, out_ch, out_frames), (rate_hz, 2, frames))
        for c in range(2):
            self.assertEqual(out_channels[c], orig_channels[c])
        self.assertEqual(_sha256_file(src), src_hash)

    def test_unitary_mask_identity_zero_db_spectral_gain(self) -> None:
        rate_hz = 16000
        frames = 512 * 8 + 211
        orig_channels = _make_stereo_rich_signal(rate_hz, frames)
        src = _write_wav_channels(self.temp_dir / "source_zero_db.wav", rate_hz, orig_channels)
        out_path = self.temp_dir / "treated_zero_db.wav"

        op = SpectralGainOp(
            span=SampleSpan(0, frames),
            band=FrequencyBand(200.0, 4000.0),
            gain_db=0.0,
        )
        request = RenderRequest(
            source=src,
            operations=(op,),
            outputs=("treated",),
            output_paths={"treated": out_path},
        )
        result = render(request, return_samples=True)

        self.assertIsNotNone(result.treated_float)
        max_norm_err = 0.0
        for c in range(2):
            for i in range(frames):
                err = abs(result.treated_float[c][i] - orig_channels[c][i]) / 32768.0
                if err > max_norm_err:
                    max_norm_err = err
        self.assertLess(max_norm_err, 1e-5)

        _, _, _, out_channels = _read_wav_channels(out_path)
        for c in range(2):
            self.assertEqual(out_channels[c], orig_channels[c])

    def test_impulse_at_first_and_last_frame_mono_and_stereo(self) -> None:
        rate_hz = 16000
        frames = 512 * 7 + 137  # Non-multiple of HOP=512.

        for channels in (1, 2):
            with self.subTest(channels=channels):
                ch_data = [array("h", [0]) * frames for _ in range(channels)]
                ch_data[0][0] = 20000
                ch_data[0][frames - 1] = -20000
                if channels == 2:
                    ch_data[1][0] = -20000
                    ch_data[1][frames - 1] = 20000

                src = _write_wav_channels(
                    self.temp_dir / f"impulse_ch{channels}.wav", rate_hz, ch_data
                )
                out_path = self.temp_dir / f"impulse_ch{channels}_out.wav"

                result = render(
                    RenderRequest(
                        source=src,
                        operations=(),
                        outputs=("treated",),
                        output_paths={"treated": out_path},
                    ),
                    return_samples=True,
                )

                self.assertIsNotNone(result.treated_float)
                for c in range(channels):
                    first_err = abs(result.treated_float[c][0] - ch_data[c][0]) / 32768.0
                    last_err = (
                        abs(result.treated_float[c][frames - 1] - ch_data[c][frames - 1])
                        / 32768.0
                    )
                    self.assertLess(first_err, 1e-5)
                    self.assertLess(last_err, 1e-5)

                    max_err = max(
                        abs(result.treated_float[c][i] - ch_data[c][i]) / 32768.0
                        for i in range(frames)
                    )
                    self.assertLess(max_err, 1e-5)

                _, out_ch, out_frames, out_channels = _read_wav_channels(out_path)
                self.assertEqual((out_ch, out_frames), (channels, frames))
                for c in range(channels):
                    self.assertEqual(out_channels[c][0], ch_data[c][0])
                    self.assertEqual(out_channels[c][frames - 1], ch_data[c][frames - 1])
                    self.assertEqual(out_channels[c], ch_data[c])

    def test_irregular_block_size_and_partial_span(self) -> None:
        rate_hz = 16000
        total_frames = 512 * 10 + 250
        orig_channels = _make_stereo_rich_signal(rate_hz, total_frames)
        src = _write_wav_channels(self.temp_dir / "partial_src.wav", rate_hz, orig_channels)
        out_path = self.temp_dir / "partial_out.wav"

        span = SampleSpan(333, 512 * 5 + 77)
        result = render(
            RenderRequest(
                source=src,
                span=span,
                operations=(),
                outputs=("treated",),
                output_paths={"treated": out_path},
                block_frames=700,
            ),
            return_samples=True,
        )

        self.assertIsNotNone(result.treated_float)
        expected_frames = span.frames
        out_rate, out_ch, out_frames, out_channels = _read_wav_channels(out_path)
        self.assertEqual((out_rate, out_ch, out_frames), (rate_hz, 2, expected_frames))

        for c in range(2):
            expected_slice = orig_channels[c][span.start_frame : span.end_frame]
            self.assertEqual(len(result.treated_float[c]), expected_frames)
            max_err = max(
                abs(result.treated_float[c][i] - expected_slice[i]) / 32768.0
                for i in range(expected_frames)
            )
            self.assertLess(max_err, 1e-5)
            self.assertEqual(out_channels[c], expected_slice)

        # Out-of-range span must raise ValueError and leave no output.
        bad_out = self.temp_dir / "bad_span_out.wav"
        with self.assertRaises(ValueError):
            render(
                RenderRequest(
                    source=src,
                    span=SampleSpan(0, total_frames + 1),
                    operations=(),
                    outputs=("treated",),
                    output_paths={"treated": bad_out},
                )
            )
        self.assertFalse(bad_out.exists())

    def test_treated_and_residual_alignment_and_tone_separation(self) -> None:
        rate_hz = 16000
        frames = 16000  # 1.0 s
        two_pi = 2.0 * math.pi / rate_hz

        orig_channels = [array("h"), array("h")]
        for i in range(frames):
            lv = 9000.0 * math.sin(two_pi * 1000.0 * i) + 9000.0 * math.sin(
                two_pi * 3000.0 * i + 0.3
            )
            rv = 8000.0 * math.sin(two_pi * 1000.0 * i + 0.7) + 8500.0 * math.sin(
                two_pi * 3000.0 * i
            )
            orig_channels[0].append(_clamp_pcm16(lv))
            orig_channels[1].append(_clamp_pcm16(rv))

        src = _write_wav_channels(self.temp_dir / "two_tones.wav", rate_hz, orig_channels)
        src_hash = _sha256_file(src)
        treated_path = self.temp_dir / "treated.wav"
        residual_path = self.temp_dir / "residual.wav"

        op = SpectralGainOp(
            span=SampleSpan(0, frames),
            band=FrequencyBand(800.0, 1200.0),
            gain_db=-18.0,
        )
        result = render(
            RenderRequest(
                source=src,
                operations=(op,),
                outputs=("treated", "residual"),
                output_paths={"treated": treated_path, "residual": residual_path},
            ),
            return_samples=True,
        )

        self.assertIsNotNone(result.treated_float)
        self.assertIsNotNone(result.residual_float)

        max_sum_err = 0.0
        for c in range(2):
            for i in range(frames):
                recon = result.treated_float[c][i] + result.residual_float[c][i]
                err = abs(recon - orig_channels[c][i]) / 32768.0
                if err > max_sum_err:
                    max_sum_err = err
        self.assertLess(max_sum_err, 1e-5)

        t_rate, t_ch, t_frames, treated_pcm = _read_wav_channels(treated_path)
        r_rate, r_ch, r_frames, residual_pcm = _read_wav_channels(residual_path)
        self.assertEqual((t_rate, t_ch, t_frames), (rate_hz, 2, frames))
        self.assertEqual((r_rate, r_ch, r_frames), (rate_hz, 2, frames))

        for c in range(2):
            for i in range(frames):
                self.assertEqual(treated_pcm[c][i] + residual_pcm[c][i], orig_channels[c][i])

            orig_1k = _tone_level_db(orig_channels[c], rate_hz, 1000.0)
            orig_3k = _tone_level_db(orig_channels[c], rate_hz, 3000.0)
            treated_1k = _tone_level_db(treated_pcm[c], rate_hz, 1000.0)
            treated_3k = _tone_level_db(treated_pcm[c], rate_hz, 3000.0)
            resid_1k = _tone_level_db(residual_pcm[c], rate_hz, 1000.0)
            resid_3k = _tone_level_db(residual_pcm[c], rate_hz, 3000.0)

            # 1000 Hz tone attenuated in treated and present in residual.
            self.assertLess(treated_1k, orig_1k - 10.0)
            self.assertGreater(resid_1k, orig_1k - 4.0)

            # 3000 Hz tone preserved in treated and suppressed in residual.
            self.assertAlmostEqual(treated_3k, orig_3k, delta=1.5)
            self.assertLess(resid_3k, orig_3k - 15.0)

        self.assertEqual(_sha256_file(src), src_hash)

    def test_cancellation_mid_render_raises_and_leaves_no_files(self) -> None:
        rate_hz = 16000
        frames = 512 * 16
        orig_channels = _make_stereo_rich_signal(rate_hz, frames)
        src = _write_wav_channels(self.temp_dir / "cancel_src.wav", rate_hz, orig_channels)
        out_dir = self.temp_dir / "cancel_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        treated_path = out_dir / "treated.wav"
        residual_path = out_dir / "residual.wav"

        checks = {"count": 0}

        def cancel_after_first() -> bool:
            checks["count"] += 1
            return checks["count"] >= 2

        with self.assertRaises(RenderCancelled):
            render(
                RenderRequest(
                    source=src,
                    operations=(),
                    outputs=("treated", "residual"),
                    output_paths={"treated": treated_path, "residual": residual_path},
                    block_frames=512,
                ),
                is_cancelled=cancel_after_first,
            )

        self.assertFalse(treated_path.exists())
        self.assertFalse(residual_path.exists())
        leftover = list(out_dir.iterdir())
        self.assertEqual(leftover, [])

    def test_existing_destination_raises_and_preserves_sentinel(self) -> None:
        rate_hz = 16000
        frames = 4096
        orig_channels = _make_stereo_rich_signal(rate_hz, frames)
        src = _write_wav_channels(self.temp_dir / "dest_src.wav", rate_hz, orig_channels)
        out_dir = self.temp_dir / "dest_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = out_dir / "existing.wav"
        sentinel = b"SENTINEL-DO-NOT-OVERWRITE-0123456789"
        existing.write_bytes(sentinel)

        with self.assertRaises(ValueError):
            render(
                RenderRequest(
                    source=src,
                    operations=(),
                    outputs=("treated",),
                    output_paths={"treated": existing},
                )
            )

        self.assertEqual(existing.read_bytes(), sentinel)
        tmp_files = [p for p in out_dir.iterdir() if p.suffix == ".tmp"]
        self.assertEqual(tmp_files, [])

    def test_stale_expected_fingerprint_and_external_modification_abort(self) -> None:
        rate_hz = 16000
        frames = 512 * 8
        orig_channels = _make_stereo_rich_signal(rate_hz, frames)
        src = _write_wav_channels(self.temp_dir / "fp_src.wav", rate_hz, orig_channels)
        fp = SourceFingerprint.from_path(src)
        stale_fp = SourceFingerprint(path=fp.path, size=fp.size + 4, mtime_ns=fp.mtime_ns)

        out_dir = self.temp_dir / "fp_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_stale = out_dir / "stale.wav"

        with self.assertRaises(ValueError):
            render(
                RenderRequest(
                    source=src,
                    operations=(),
                    outputs=("treated",),
                    output_paths={"treated": out_stale},
                    expected_fingerprint=stale_fp,
                )
            )
        self.assertFalse(out_stale.exists())
        self.assertEqual(list(out_dir.iterdir()), [])

        # Simulate external source modification during render before publish.
        out_modified = out_dir / "modified.wav"
        mutated = {"done": False}

        def mutate_source(_event: object) -> None:
            if not mutated["done"]:
                mutated["done"] = True
                st = os.stat(src)
                os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

        with self.assertRaises(ValueError):
            render(
                RenderRequest(
                    source=src,
                    operations=(),
                    outputs=("treated",),
                    output_paths={"treated": out_modified},
                    expected_fingerprint=fp,
                    block_frames=512,
                ),
                on_event=mutate_source,
            )
        self.assertFalse(out_modified.exists())
        self.assertEqual(list(out_dir.iterdir()), [])

    def test_cli_denoise_with_residual_output(self) -> None:
        rate_hz = 16000
        frames = 16000  # 1.0 s
        rng = random.Random(99)
        two_pi = 2.0 * math.pi / rate_hz

        ch_l = array("h")
        ch_r = array("h")
        for i in range(frames):
            noise_l = rng.uniform(-1800.0, 1800.0)
            noise_r = rng.uniform(-1400.0, 1400.0)
            tone = 8000.0 * math.sin(two_pi * 880.0 * i) if i >= 8000 else 0.0
            ch_l.append(_clamp_pcm16(noise_l + tone))
            ch_r.append(_clamp_pcm16(noise_r + tone))

        src = _write_wav_channels(self.temp_dir / "cli_src.wav", rate_hz, [ch_l, ch_r])
        src_hash = _sha256_file(src)
        treated_path = self.temp_dir / "cli_treated.wav"
        residual_path = self.temp_dir / "cli_residual.wav"

        proc = subprocess.run(
            [
                sys.executable,
                str(AUDIO_PY),
                "denoise",
                str(src),
                str(treated_path),
                "--profile-start",
                "0.0",
                "--profile-end",
                "0.3",
                "--db",
                "12",
                "--residual",
                str(residual_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"CLI failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )

        self.assertTrue(treated_path.exists())
        self.assertTrue(residual_path.exists())

        t_info = probe(treated_path)
        r_info = probe(residual_path)
        self.assertEqual((t_info.rate_hz, t_info.channels, t_info.frames), (rate_hz, 2, frames))
        self.assertEqual((r_info.rate_hz, r_info.channels, r_info.frames), (rate_hz, 2, frames))
        self.assertEqual(_sha256_file(src), src_hash)


if __name__ == "__main__":
    unittest.main()
