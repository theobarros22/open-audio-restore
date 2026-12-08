"""Tests for persistent markers/regions, legacy migration, EditHistory, and region render parity."""

from __future__ import annotations

from array import array
import hashlib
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

TEST_OUTPUT_ROOT = REPO_ROOT / "test-output" / "p2-regions-tests"

from oar.audio_io import probe  # noqa: E402
from oar.history import EditHistory, HistoryEntry  # noqa: E402
from oar.project import (  # noqa: E402
    PROJECT_SCHEMA_VERSION,
    Project,
    load_project,
    save_project,
)
from oar.render import (  # noqa: E402
    RenderCancelled,
    RenderRequest,
    SpectralGainOp,
    render,
)
from oar.spectral import SourceFingerprint, StftConfig  # noqa: E402
from oar.timeline import FrequencyBand, Marker, Region, SampleSpan  # noqa: E402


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _float_channels_to_pcm16_bytes(channels: tuple[array, ...]) -> bytes:
    n_channels = len(channels)
    n_frames = len(channels[0])
    if n_channels == 1:
        pcm = array("h", (_clamp_pcm16(v) for v in channels[0]))
        return _to_le_pcm16(pcm)
    interleaved = array("h")
    left, right = channels
    for i in range(n_frames):
        interleaved.append(_clamp_pcm16(left[i]))
        interleaved.append(_clamp_pcm16(right[i]))
    return _to_le_pcm16(interleaved)


def _write_test_wav(
    path: Path,
    *,
    rate_hz: int = 16000,
    channels: int = 2,
    frames: int = 12288,
    seed: int = 123,
) -> Path:
    rng = random.Random(seed)
    two_pi = 2.0 * math.pi / rate_hz
    interleaved = array("h")
    for i in range(frames):
        for ch in range(channels):
            freq = 440.0 if ch == 0 else 660.0
            val = 5500.0 * math.sin(two_pi * freq * i) + rng.uniform(-800.0, 800.0)
            interleaved.append(_clamp_pcm16(val))

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate_hz)
        wav.writeframes(_to_le_pcm16(interleaved))
    return path


class RegionsAndHistoryTests(unittest.TestCase):
    """Tests for Marker/Region models, Project persistence, EditHistory, and render parity."""

    def setUp(self) -> None:
        TEST_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="regions-hist-", dir=TEST_OUTPUT_ROOT))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _base_project(self, wav_path: Path) -> Project:
        info = probe(wav_path)
        fp = SourceFingerprint.from_path(wav_path)
        return Project(
            schema_version=PROJECT_SCHEMA_VERSION,
            source_path=str(wav_path),
            source_fingerprint=fp,
            rate_hz=info.rate_hz,
            channels=info.channels,
            frames=info.frames,
        )

    def test_marker_and_region_validation(self) -> None:
        # Valid Marker and round-trip.
        m = Marker(id="m-1", frame=1024, label="Click")
        m.validate_for(total_frames=2048)
        m.validate_for(total_frames=1024)
        self.assertEqual(Marker.from_dict(m.to_dict()), m)

        # Invalid Marker fields and from_dict errors (never KeyError).
        for bad_kwargs in (
            {"id": "", "frame": 0},
            {"id": "   ", "frame": 0},
            {"id": "m1", "frame": -1},
            {"id": "m1", "frame": True},
            {"id": "m1", "frame": 1.5},
            {"id": "m1", "frame": 0, "label": 123},
        ):
            with self.subTest(bad_marker=bad_kwargs):
                with self.assertRaises(ValueError):
                    Marker(**bad_kwargs)

        with self.assertRaises(ValueError):
            m.validate_for(total_frames=512)
        for bad_payload in (
            "not-a-dict",
            {},
            {"id": "m1"},
            {"frame": 10},
            {"id": "m1", "frame": -5},
        ):
            with self.subTest(bad_marker_dict=bad_payload):
                with self.assertRaises(ValueError):
                    Marker.from_dict(bad_payload)

        # Valid Region properties and round-trip.
        r = Region(id="r-1", start_frame=100, end_frame=500, label="Hum", channels=(0,))
        self.assertEqual(r.span, SampleSpan(100, 500))
        self.assertEqual(r.frames, 400)
        r.validate_for(total_frames=1000, total_channels=2)
        self.assertEqual(Region.from_dict(r.to_dict()), r)

        # Invalid Region fields (empty span, reversed, negative, bad channels).
        for bad_kwargs in (
            {"id": "", "start_frame": 0, "end_frame": 10},
            {"id": "r1", "start_frame": 100, "end_frame": 100},  # empty
            {"id": "r1", "start_frame": 200, "end_frame": 100},  # reversed
            {"id": "r1", "start_frame": -1, "end_frame": 10},
            {"id": "r1", "start_frame": True, "end_frame": 10},
            {"id": "r1", "start_frame": 0, "end_frame": 10, "channels": ()},
            {"id": "r1", "start_frame": 0, "end_frame": 10, "channels": (0, 0)},
            {"id": "r1", "start_frame": 0, "end_frame": 10, "channels": (-1,)},
            {"id": "r1", "start_frame": 0, "end_frame": 10, "channels": (True,)},
        ):
            with self.subTest(bad_region=bad_kwargs):
                with self.assertRaises(ValueError):
                    Region(**bad_kwargs)

        # Out-of-range frame and channel checks.
        with self.assertRaises(ValueError):
            r.validate_for(total_frames=499, total_channels=2)
        r_ch1 = Region(id="r-ch1", start_frame=0, end_frame=100, channels=(1,))
        with self.assertRaises(ValueError):
            r_ch1.validate_for(total_frames=1000, total_channels=1)

        # Invalid Region.from_dict payloads (must raise ValueError, never KeyError).
        for bad_payload in (
            None,
            {},
            {"id": "r1", "start_frame": 0},
            {"id": "r1", "end_frame": 10},
            {"start_frame": 0, "end_frame": 10},
            {"id": "r1", "start_frame": 0, "end_frame": 10, "channels": "0"},
        ):
            with self.subTest(bad_region_dict=bad_payload):
                with self.assertRaises(ValueError):
                    Region.from_dict(bad_payload)

        # Duplicate IDs rejected in Project, while duplicate labels & overlapping spans are allowed.
        wav_path = _write_test_wav(self.temp_dir / "val.wav", channels=2, frames=4096)
        base = self._base_project(wav_path)

        overlap_a = Region(id="reg-a", start_frame=200, end_frame=1200, label="Same Label")
        overlap_b = Region(id="reg-b", start_frame=800, end_frame=1800, label="Same Label")
        with_overlaps = base.with_region_added(overlap_a).with_region_added(overlap_b)
        self.assertEqual(len(with_overlaps.regions), 2)

        with self.assertRaises(ValueError):
            with_overlaps.with_region_added(
                Region(id="reg-a", start_frame=10, end_frame=20, label="Dup ID")
            )

        with_m = base.with_marker_added(Marker(id="mk-1", frame=100, label="Dup"))
        with self.assertRaises(ValueError):
            with_m.with_marker_added(Marker(id="mk-1", frame=200, label="Dup"))

        # Out-of-range marker/region rejected against Project frames/channels.
        with self.assertRaises(ValueError):
            base.with_marker_added(Marker(id="mk-oob", frame=4097))
        with self.assertRaises(ValueError):
            base.with_region_added(Region(id="reg-oob", start_frame=0, end_frame=4097))
        with self.assertRaises(ValueError):
            base.with_region_added(Region(id="reg-ch-oob", start_frame=0, end_frame=100, channels=(2,)))

    def test_project_save_reload_markers_and_regions(self) -> None:
        wav_path = _write_test_wav(self.temp_dir / "persist.wav", channels=2, frames=8192)
        project = (
            self._base_project(wav_path)
            .with_marker_added(Marker(id="mk-start", frame=0, label="Inicio"))
            .with_marker_added(Marker(id="mk-click", frame=4096, label="Estalo"))
            .with_region_added(
                Region(id="rg-1", start_frame=512, end_frame=3072, label="Zumbido", channels=(0,))
            )
            .with_region_added(
                Region(id="rg-2", start_frame=2048, end_frame=6144, label="Zumbido", channels=(0, 1))
            )
        )

        proj_path = self.temp_dir / "saved.oar.json"
        save_project(proj_path, project)
        reloaded = load_project(proj_path)

        self.assertEqual(reloaded, project)
        self.assertEqual(reloaded.markers, project.markers)
        self.assertEqual(reloaded.regions, project.regions)
        self.assertEqual(reloaded.regions[0].id, "rg-1")
        self.assertEqual(reloaded.regions[0].label, "Zumbido")
        self.assertEqual(reloaded.regions[0].start_frame, 512)
        self.assertEqual(reloaded.regions[0].end_frame, 3072)
        self.assertEqual(reloaded.regions[0].channels, (0,))
        self.assertEqual([p for p in self.temp_dir.iterdir() if p.suffix == ".tmp"], [])

        # Forbidden export keys remain rejected even when nested inside regions/markers.
        poisoned = project.to_dict()
        poisoned["regions"][0]["export_path"] = "C:/evil/out.wav"
        with self.assertRaises(ValueError):
            Project.from_dict(poisoned)

    def test_legacy_project_without_markers_or_regions_loads_cleanly(self) -> None:
        wav_path = _write_test_wav(self.temp_dir / "legacy.wav", channels=2, frames=4096)
        project = self._base_project(wav_path)
        legacy_dict = project.to_dict()
        legacy_dict.pop("markers", None)
        legacy_dict.pop("regions", None)
        self.assertNotIn("markers", legacy_dict)
        self.assertNotIn("regions", legacy_dict)

        legacy_path = self.temp_dir / "legacy_v1.oar.json"
        legacy_path.write_text(json.dumps(legacy_dict, indent=2), encoding="utf-8")

        loaded = load_project(legacy_path)
        self.assertEqual(loaded.markers, ())
        self.assertEqual(loaded.regions, ())
        self.assertEqual(loaded, project)

    def test_edit_history_undo_redo_and_branch_monotonic_revision(self) -> None:
        wav_path = _write_test_wav(self.temp_dir / "hist.wav", channels=2, frames=8192)
        p0 = self._base_project(wav_path)
        history = EditHistory(p0, description="Abrir projeto")

        self.assertEqual(history.revision_id, 1)
        self.assertFalse(history.can_undo)
        self.assertFalse(history.can_redo)
        self.assertEqual(history.undo_count, 0)
        self.assertEqual(history.redo_count, 0)

        with self.assertRaises(ValueError):
            history.undo()
        with self.assertRaises(ValueError):
            history.redo()

        # 1. Create region.
        reg = Region(id="rg-hum", start_frame=1024, end_frame=4096, label="Ruido", channels=(0,))
        p1 = history.current_project.with_region_added(reg)
        e1 = history.commit(p1, "Criar regiao")
        self.assertIsInstance(e1, HistoryEntry)
        self.assertEqual(e1.revision_id, 2)

        # 2. Rename region.
        p2 = history.current_project.with_region_renamed("rg-hum", "Zumbido 60Hz")
        e2 = history.commit(p2, "Renomear regiao")
        self.assertEqual(e2.revision_id, 3)
        self.assertEqual(history.current_project.regions[0].label, "Zumbido 60Hz")

        # 3. Delete region.
        p3 = history.current_project.with_region_deleted("rg-hum")
        e3 = history.commit(p3, "Apagar regiao")
        self.assertEqual(e3.revision_id, 4)
        self.assertEqual(history.current_project.regions, ())
        self.assertEqual(history.undo_count, 3)
        self.assertEqual(history.redo_count, 0)

        # Undo all the way back and verify exact state at every step.
        self.assertEqual(history.undo().project, p2)
        self.assertEqual(history.revision_id, 3)
        self.assertEqual(history.undo().project, p1)
        self.assertEqual(history.revision_id, 2)
        self.assertEqual(history.undo().project, p0)
        self.assertEqual(history.revision_id, 1)
        self.assertFalse(history.can_undo)
        self.assertTrue(history.can_redo)
        self.assertEqual(history.redo_count, 3)

        # Redo forward twice -> back to p2.
        self.assertEqual(history.redo().project, p1)
        self.assertEqual(history.redo().project, p2)
        self.assertEqual(history.revision_id, 3)
        self.assertTrue(history.can_redo)

        # New edit after undo invalidates redo and allocates monotonic revision_id > 4.
        p_branch = history.current_project.with_marker_added(Marker(id="mk-b", frame=2048, label="Corte"))
        e_branch = history.commit(p_branch, "Adicionar marcador")
        self.assertFalse(history.can_redo)
        self.assertEqual(history.redo_count, 0)
        self.assertEqual(e_branch.revision_id, 5)
        self.assertNotEqual(e_branch.revision_id, e3.revision_id)
        self.assertTrue(history.is_current_revision(5))
        self.assertFalse(history.is_current_revision(4))

    def test_failed_validation_cancelled_render_and_stale_revision_detection(self) -> None:
        wav_path = _write_test_wav(self.temp_dir / "stale.wav", channels=2, frames=8192)
        p0 = self._base_project(wav_path)
        history = EditHistory(p0)

        p1 = p0.with_region_added(Region(id="rg-1", start_frame=512, end_frame=4608, label="Trecho"))
        history.commit(p1, "Adicionar regiao")
        rev_before = history.revision_id
        undo_before = history.undo_count

        # Failed validation does not move history cursor or consume revision.
        with self.assertRaises(ValueError):
            history.current_project.with_region_deleted("nonexistent-id")
        with self.assertRaises(ValueError):
            history.commit("not-a-project", "invalido")  # type: ignore[arg-type]
        self.assertEqual(history.revision_id, rev_before)
        self.assertEqual(history.undo_count, undo_before)
        self.assertEqual(history.current_project, p1)

        # Cancelled render does not alter history cursor.
        cfg = StftConfig(fft_size=1024, hop_size=256, window="hann")
        req = RenderRequest(
            source=wav_path,
            span=p1.regions[0].span,
            operations=(
                SpectralGainOp(
                    span=p1.regions[0].span,
                    band=FrequencyBand(200.0, 1000.0),
                    gain_db=-6.0,
                ),
            ),
            config=cfg,
        )
        with self.assertRaises(RenderCancelled):
            render(req, is_cancelled=lambda: True)
        self.assertEqual(history.revision_id, rev_before)
        self.assertEqual(history.current_project, p1)

        # Switching revision mid-render makes pinned revision stale.
        pinned_rev = history.revision_id
        switched = False

        def on_event(_event: dict) -> None:
            nonlocal switched
            if not switched:
                switched = True
                history.undo()

        result = render(req, on_event=on_event, return_samples=True)
        self.assertIsNotNone(result.treated_float)
        self.assertTrue(switched)
        self.assertFalse(history.is_current_revision(pinned_rev))
        self.assertTrue(history.is_current_revision(history.revision_id))

    def test_region_preview_vs_export_parity_and_source_immutability(self) -> None:
        wav_path = _write_test_wav(self.temp_dir / "parity.wav", channels=2, frames=12288)
        source_sha_before = _sha256_file(wav_path)

        region = Region(
            id="rg-left-hum",
            start_frame=2048,
            end_frame=8192,
            label="Zumbido canal esquerdo",
            channels=(0,),
        )
        cfg = StftConfig(fft_size=1024, hop_size=256, window="hann")
        op = SpectralGainOp(
            span=region.span,
            band=FrequencyBand(300.0, 600.0),
            gain_db=-12.0,
            channels=region.channels,
            fade_frames=256,
            fade_hz=40.0,
        )

        # Preview render (in-memory float samples, no WAV written).
        preview_res = render(
            RenderRequest(
                source=wav_path,
                span=region.span,
                operations=(op,),
                outputs=("treated",),
                output_paths=None,
                config=cfg,
            ),
            return_samples=True,
        )
        self.assertIsNotNone(preview_res.treated_float)
        self.assertEqual(preview_res.frames, region.frames)
        assert preview_res.treated_float is not None
        preview_pcm_bytes = _float_channels_to_pcm16_bytes(preview_res.treated_float)
        preview_pcm_sha = hashlib.sha256(preview_pcm_bytes).hexdigest()

        # Export render (atomic WAV written to disk).
        export_path = self.temp_dir / "region_export.wav"
        export_res = render(
            RenderRequest(
                source=wav_path,
                span=region.span,
                operations=(op,),
                outputs=("treated",),
                output_paths={"treated": export_path},
                config=cfg,
            ),
            return_samples=False,
        )
        self.assertEqual(export_res.frames, region.frames)
        self.assertTrue(export_path.is_file())

        with wave.open(str(export_path), "rb") as exported_wav:
            self.assertEqual(exported_wav.getnframes(), region.frames)
            self.assertEqual(exported_wav.getnchannels(), 2)
            export_pcm_bytes = exported_wav.readframes(exported_wav.getnframes())

        export_pcm_sha = hashlib.sha256(export_pcm_bytes).hexdigest()
        self.assertEqual(export_pcm_sha, preview_pcm_sha)
        self.assertEqual(_sha256_file(wav_path), source_sha_before)


if __name__ == "__main__":
    unittest.main()
