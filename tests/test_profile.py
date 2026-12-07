"""Tests for per-channel noise profile learning, serialization, compatibility, and reuse."""

from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unittest
import wave

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TEST_OUTPUT_ROOT = REPO_ROOT / "test-output" / "p2-tests"

from oar.audio_io import probe  # noqa: E402
from oar.profile import (  # noqa: E402
    PROFILE_SCHEMA_VERSION,
    NoiseProfile,
    learn_profile,
)
from oar.render import (  # noqa: E402
    ProfileDenoiseOp,
    RenderRequest,
    render,
)
from oar.spectral import StftConfig  # noqa: E402
from oar.timeline import AudioInfo, SampleSpan  # noqa: E402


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
    channels = len(channels_data)
    frames = len(channels_data[0])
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
    with wave.open(str(path), "rb") as wav:
        rate_hz = wav.getframerate()
        channels = wav.getnchannels()
        frames = wav.getnframes()
        raw = wav.readframes(frames)
    interleaved = _from_le_pcm16(raw)
    if channels == 1:
        return rate_hz, channels, frames, [interleaved]
    return rate_hz, channels, frames, [interleaved[0::2], interleaved[1::2]]


def _rms_db(samples: array, start: int, end: int) -> float:
    count = end - start
    acc = 0.0
    for idx in range(start, end):
        v = samples[idx] / 32768.0
        acc += v * v
    rms = math.sqrt(acc / max(1, count))
    return 20.0 * math.log10(max(rms, 1e-12))


def _tone_level_db(samples: array, rate_hz: int, start: int, end: int, freq_hz: float) -> float:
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


class NoiseProfileTests(unittest.TestCase):
    """Tests for NoiseProfile extraction, round-trip persistence, and validation."""

    def setUp(self) -> None:
        TEST_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="profile-", dir=TEST_OUTPUT_ROOT))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_asymmetric_stereo_fixture(
        self,
        name: str = "asymmetric_noise.wav",
        rate_hz: int = 16000,
        frames: int = 24576,
    ) -> tuple[Path, list[array]]:
        """Create stereo WAV with loud noise in L, quieter noise in R, and a 1 kHz tone in the second half."""
        rng = random.Random(1337)
        two_pi = 2.0 * math.pi / rate_hz
        tone_start = frames // 2

        left = array("h")
        right = array("h")
        for i in range(frames):
            noise_l = rng.uniform(-3200.0, 3200.0)
            noise_r = rng.uniform(-700.0, 700.0)
            tone = 12000.0 * math.sin(two_pi * 1000.0 * i) if i >= tone_start else 0.0
            left.append(_clamp_pcm16(noise_l + tone))
            right.append(_clamp_pcm16(noise_r + tone))

        path = _write_wav_channels(self.temp_dir / name, rate_hz, [left, right])
        return path, [left, right]

    def test_per_channel_noise_profile_learning_round_trip_and_reuse(self) -> None:
        rate_hz = 16000
        frames = 24576
        src, orig_channels = self._make_asymmetric_stereo_fixture(
            rate_hz=rate_hz, frames=frames
        )
        cfg = StftConfig(fft_size=2048, hop_size=512, window="hann")
        noise_span = SampleSpan(0, 4 * cfg.fft_size)

        profile = learn_profile(src, noise_span, config=cfg, profile_id="room-noise")
        self.assertEqual(profile.schema_version, PROFILE_SCHEMA_VERSION)
        self.assertEqual(profile.profile_id, "room-noise")
        self.assertEqual(profile.rate_hz, rate_hz)
        self.assertEqual(profile.channels, 2)
        self.assertEqual(profile.channel_names, ("L", "R"))
        self.assertEqual(profile.fft_size, cfg.fft_size)
        self.assertEqual(profile.hop_size, cfg.hop_size)
        self.assertEqual(profile.warnings, ())
        self.assertEqual(len(profile.power_bins), 2)
        self.assertEqual(len(profile.power_bins[0]), cfg.fft_size)
        self.assertEqual(len(profile.power_bins[1]), cfg.fft_size)

        # Left channel noise amplitude is ~4.5x right channel -> power ratio > 10x.
        mean_power_l = sum(profile.power_bins[0]) / cfg.fft_size
        mean_power_r = sum(profile.power_bins[1]) / cfg.fft_size
        self.assertGreater(mean_power_l, mean_power_r * 10.0)

        # Exact JSON dict round-trip.
        serialized = json.loads(json.dumps(profile.to_dict()))
        reloaded = NoiseProfile.from_dict(serialized)
        self.assertEqual(reloaded, profile)
        self.assertEqual(reloaded.power_bins, profile.power_bins)

        # Reuse deserialized profile in render() with ProfileDenoiseOp.
        treated_path = self.temp_dir / "denoised.wav"
        render(
            RenderRequest(
                source=src,
                operations=(ProfileDenoiseOp(profile_id=reloaded.profile_id, limit_db=12.0),),
                outputs=("treated",),
                output_paths={"treated": treated_path},
                profiles={reloaded.profile_id: reloaded},
                config=cfg,
            )
        )

        out_rate, out_ch, out_frames, treated_channels = _read_wav_channels(treated_path)
        self.assertEqual((out_rate, out_ch, out_frames), (rate_hz, 2, frames))

        # Measure noise reduction in the interior of the noise-only first half.
        noise_eval_start = 1024
        noise_eval_end = (frames // 2) - 1024
        tone_eval_start = (frames // 2) + 2048
        tone_eval_end = frames - 1024

        for c in range(2):
            orig_noise_db = _rms_db(orig_channels[c], noise_eval_start, noise_eval_end)
            treated_noise_db = _rms_db(treated_channels[c], noise_eval_start, noise_eval_end)
            reduction_db = orig_noise_db - treated_noise_db
            self.assertGreaterEqual(
                reduction_db,
                3.0,
                msg=f"Channel {c} noise reduction was only {reduction_db:.2f} dB",
            )

            orig_tone_db = _tone_level_db(
                orig_channels[c], rate_hz, tone_eval_start, tone_eval_end, 1000.0
            )
            treated_tone_db = _tone_level_db(
                treated_channels[c], rate_hz, tone_eval_start, tone_eval_end, 1000.0
            )
            self.assertAlmostEqual(treated_tone_db, orig_tone_db, delta=2.0)

    def test_short_selection_warning_and_too_short_rejection(self) -> None:
        src, _ = self._make_asymmetric_stereo_fixture(name="short_sel.wav")
        cfg = StftConfig(fft_size=2048, hop_size=512, window="hann")

        # Span strictly shorter than fft_size must raise ValueError.
        with self.assertRaises(ValueError):
            learn_profile(src, SampleSpan(0, cfg.fft_size - 1), config=cfg)

        # Span >= fft_size and < 4 * fft_size succeeds with non-empty warnings.
        short_profile = learn_profile(
            src, SampleSpan(0, cfg.fft_size * 2), config=cfg, profile_id="short-prof"
        )
        self.assertTrue(len(short_profile.warnings) > 0)

        # Span >= 4 * fft_size succeeds with no warnings.
        full_profile = learn_profile(
            src, SampleSpan(0, cfg.fft_size * 4), config=cfg, profile_id="full-prof"
        )
        self.assertEqual(full_profile.warnings, ())

    def test_incompatible_profile_rejected_with_recapture_message(self) -> None:
        src, _ = self._make_asymmetric_stereo_fixture(name="compat_src.wav", rate_hz=16000)
        cfg = StftConfig(fft_size=2048, hop_size=512, window="hann")
        profile = learn_profile(src, SampleSpan(0, 4 * cfg.fft_size), config=cfg, profile_id="p1")
        base_info = probe(src)

        # Mismatched rate_hz
        wrong_rate_info = AudioInfo(
            path=base_info.path,
            rate_hz=48000,
            channels=base_info.channels,
            frames=base_info.frames,
        )
        with self.assertRaises(ValueError) as ctx_rate:
            profile.validate_compatible(wrong_rate_info, cfg)
        msg_rate = str(ctx_rate.exception).lower()
        self.assertTrue("incompatible" in msg_rate or "recapture" in msg_rate)

        # Mismatched channels
        wrong_ch_info = AudioInfo(
            path=base_info.path,
            rate_hz=base_info.rate_hz,
            channels=1,
            frames=base_info.frames,
        )
        with self.assertRaises(ValueError) as ctx_ch:
            profile.validate_compatible(wrong_ch_info, cfg)
        msg_ch = str(ctx_ch.exception).lower()
        self.assertTrue("incompatible" in msg_ch or "recapture" in msg_ch)

        # Mismatched fft_size (both direct validation and via render())
        wrong_fft_cfg = StftConfig(fft_size=1024, hop_size=256, window="hann")
        with self.assertRaises(ValueError) as ctx_fft:
            profile.validate_compatible(base_info, wrong_fft_cfg)
        msg_fft = str(ctx_fft.exception).lower()
        self.assertTrue("incompatible" in msg_fft or "recapture" in msg_fft)

        out_path = self.temp_dir / "should_not_exist.wav"
        with self.assertRaises(ValueError) as ctx_render:
            render(
                RenderRequest(
                    source=src,
                    operations=(ProfileDenoiseOp(profile_id=profile.profile_id, limit_db=10.0),),
                    outputs=("treated",),
                    output_paths={"treated": out_path},
                    profiles={profile.profile_id: profile},
                    config=wrong_fft_cfg,
                )
            )
        msg_render = str(ctx_render.exception).lower()
        self.assertTrue("incompatible" in msg_render or "recapture" in msg_render)
        self.assertFalse(out_path.exists())


if __name__ == "__main__":
    unittest.main()
