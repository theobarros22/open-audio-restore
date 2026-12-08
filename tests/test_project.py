"""Tests for versioned Project persistence, security validation, and source relinking."""

from __future__ import annotations

from array import array
import json
import hashlib
import math
import os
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
from oar.profile import learn_profile  # noqa: E402
from oar.project import (  # noqa: E402
    PROJECT_SCHEMA_VERSION,
    Project,
    load_project,
    resolve_project_source,
    save_project,
)
from oar.render import ProfileDenoiseOp, SpectralGainOp  # noqa: E402
from oar.spectral import SourceFingerprint, StftConfig  # noqa: E402
from oar.timeline import FrequencyBand, SampleSpan  # noqa: E402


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


def _write_test_wav(
    path: Path,
    *,
    rate_hz: int = 16000,
    channels: int = 2,
    frames: int = 12288,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    two_pi = 2.0 * math.pi / rate_hz
    interleaved = array("h")
    for i in range(frames):
        for ch in range(channels):
            freq = 440.0 if ch == 0 else 660.0
            val = 6000.0 * math.sin(two_pi * freq * i) + rng.uniform(-900.0, 900.0)
            interleaved.append(_clamp_pcm16(val))

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate_hz)
        wav.writeframes(_to_le_pcm16(interleaved))
    return path


class ProjectPersistenceTests(unittest.TestCase):
    """Tests for Project round-trip, transactional save, export-path rejection, and source relink."""

    def setUp(self) -> None:
        TEST_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="project-", dir=TEST_OUTPUT_ROOT))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _build_sample_project(self, wav_path: Path) -> Project:
        info = probe(wav_path)
        fp = SourceFingerprint.from_path(wav_path)
        cfg = StftConfig(fft_size=2048, hop_size=512, window="hann")
        profile = learn_profile(
            wav_path,
            SampleSpan(0, 4 * cfg.fft_size),
            config=cfg,
            profile_id="room-noise",
            info=info,
        )
        ops = (
            ProfileDenoiseOp(profile_id=profile.profile_id, limit_db=10.0).to_dict(),
            SpectralGainOp(
                span=SampleSpan(1024, 6144),
                band=FrequencyBand(100.0, 240.0),
                gain_db=-6.0,
            ).to_dict(),
        )
        renders = (
            {
                "render_id": "render-001",
                "outputs": ["treated", "residual"],
                "frames": info.frames,
                "rate_hz": info.rate_hz,
                "output_hashes": {
                    "treated": "a" * 64,
                    "residual": "b" * 64,
                },
            },
        )
        return Project(
            schema_version=PROJECT_SCHEMA_VERSION,
            source_path=str(wav_path),
            source_fingerprint=fp,
            source_sha256=hashlib.sha256(wav_path.read_bytes()).hexdigest(),
            rate_hz=info.rate_hz,
            channels=info.channels,
            frames=info.frames,
            selections=(SampleSpan(0, 4 * cfg.fft_size), SampleSpan(1024, 6144)),
            profiles={profile.profile_id: profile},
            operations=ops,
            renders=renders,
        )

    def test_round_trip_and_transactional_save(self) -> None:
        wav_path = _write_test_wav(self.temp_dir / "take1.wav")
        project = self._build_sample_project(wav_path)

        proj_dir = self.temp_dir / "proj_dir"
        proj_path = proj_dir / "session.oar.json"

        saved_path = save_project(proj_path, project)
        self.assertEqual(saved_path, proj_path)
        self.assertTrue(proj_path.is_file())

        # Zero leftover .tmp files in the project directory.
        leftover_tmp = [p for p in proj_dir.iterdir() if p.suffix == ".tmp"]
        self.assertEqual(leftover_tmp, [])

        reloaded = load_project(proj_path)
        self.assertEqual(reloaded, project)
        self.assertEqual(reloaded.selections, project.selections)
        self.assertEqual(reloaded.profiles, project.profiles)
        self.assertEqual(reloaded.operations, project.operations)
        self.assertEqual(reloaded.renders, project.renders)

        # Updating an existing project file atomically also leaves zero .tmp files.
        updated = Project(
            schema_version=project.schema_version,
            source_path=project.source_path,
            source_fingerprint=project.source_fingerprint,
            source_sha256=project.source_sha256,
            rate_hz=project.rate_hz,
            channels=project.channels,
            frames=project.frames,
            selections=(SampleSpan(512, 4096),),
            profiles=project.profiles,
            operations=project.operations,
            renders=project.renders,
        )
        save_project(proj_path, updated)
        self.assertEqual(load_project(proj_path), updated)
        self.assertEqual([p for p in proj_dir.iterdir() if p.suffix == ".tmp"], [])

    def test_embedded_export_paths_rejected(self) -> None:
        wav_path = _write_test_wav(self.temp_dir / "sec.wav")
        project = self._build_sample_project(wav_path)
        base_dict = project.to_dict()

        forbidden_cases = [
            ("top_output_path", lambda d: d.__setitem__("output_path", "C:/evil/out.wav")),
            ("top_export_path", lambda d: d.__setitem__("export_path", "C:/evil/out.wav")),
            ("op_output_path", lambda d: d["operations"][0].__setitem__("output_path", "out.wav")),
            (
                "render_export_path",
                lambda d: d["renders"][0].__setitem__("export_path", "C:/evil/export.wav"),
            ),
            (
                "render_output_paths",
                lambda d: d["renders"][0].__setitem__("output_paths", {"treated": "out.wav"}),
            ),
        ]

        for label, mutate in forbidden_cases:
            with self.subTest(case=label):
                poisoned = json.loads(json.dumps(base_dict))
                mutate(poisoned)

                with self.assertRaises(ValueError):
                    Project.from_dict(poisoned)

                poisoned_file = self.temp_dir / f"poisoned_{label}.oar.json"
                poisoned_file.write_text(json.dumps(poisoned), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_project(poisoned_file)

    def test_source_resolution_external_modification_and_relink(self) -> None:
        wav_path = _write_test_wav(self.temp_dir / "original.wav", frames=12288)
        project = self._build_sample_project(wav_path)

        # Unchanged source resolves cleanly.
        resolved = resolve_project_source(project)
        self.assertEqual(resolved, wav_path.resolve())

        # Keep an exact copy before mutating/deleting the original for relink tests.
        exact_copy = self.temp_dir / "relocated_copy.wav"
        shutil.copyfile(wav_path, exact_copy)

        # External modification (mtime change) invalidates source resolution.
        st = os.stat(wav_path)
        os.utime(wav_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        with self.assertRaises(ValueError):
            resolve_project_source(project)

        # External modification (size change) also invalidates source resolution.
        _write_test_wav(wav_path, frames=14000, seed=99)
        with self.assertRaises(ValueError):
            resolve_project_source(project)

        # Missing source raises FileNotFoundError.
        wav_path.unlink()
        with self.assertRaises(FileNotFoundError):
            resolve_project_source(project)

        # Relinking to an exact copy (matching size & format) succeeds.
        relinked = resolve_project_source(project, candidate_path=exact_copy)
        self.assertEqual(relinked, exact_copy.resolve())

        # Relinking to a different WAV (different frame count / channels / rate) raises ValueError.
        wrong_frames = _write_test_wav(
            self.temp_dir / "wrong_frames.wav", rate_hz=16000, channels=2, frames=10000
        )
        wrong_channels = _write_test_wav(
            self.temp_dir / "wrong_channels.wav", rate_hz=16000, channels=1, frames=12288
        )
        wrong_rate = _write_test_wav(
            self.temp_dir / "wrong_rate.wav", rate_hz=44100, channels=2, frames=12288
        )
        for bad_candidate in (wrong_frames, wrong_channels, wrong_rate):
            with self.subTest(candidate=bad_candidate.name):
                with self.assertRaises(ValueError):
                    resolve_project_source(project, candidate_path=bad_candidate)


if __name__ == "__main__":
    unittest.main()
