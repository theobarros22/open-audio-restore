"""Tests for timeline frequency/time helpers and chunked spectral analysis."""

from __future__ import annotations

from array import array
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock
import wave

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TEST_OUTPUT_ROOT = REPO_ROOT / "test-output" / "p1-spectral-tests"

from oar.audio_io import DEFAULT_BLOCK_FRAMES  # noqa: E402
from oar.spectral import (  # noqa: E402
    DEFAULT_TILE_COLUMNS,
    PALETTES,
    SourceFingerprint,
    SpectrogramCache,
    SpectrogramTile,
    SpectrogramView,
    StftConfig,
    analyze_tile,
    choose_level,
    render_ppm,
)
from oar.timeline import (  # noqa: E402
    FrequencyBand,
    SampleSpan,
    frame_to_seconds,
    seconds_to_frame,
)


def _to_le_pcm16(samples: array) -> bytes:
    out = array("h", samples)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def _clamp_pcm16(value: float) -> int:
    rounded = round(value)
    if rounded > 32767:
        return 32767
    if rounded < -32768:
        return -32768
    return rounded


def _write_stereo_sine_wav(
    path: Path,
    *,
    rate_hz: int,
    frames: int,
    freq_l_hz: float,
    freq_r_hz: float,
    amp_l: float = 0.85,
    amp_r: float = 0.85,
    phase_l: float = 0.0,
    phase_r: float = 0.0,
) -> Path:
    """Write a deterministic 16-bit PCM stereo WAV with independent L/R sines."""
    two_pi_over_rate = 2.0 * math.pi / rate_hz
    scale_l = 32767.0 * amp_l
    scale_r = 32767.0 * amp_r
    interleaved = array("h")
    for i in range(frames):
        lv = _clamp_pcm16(scale_l * math.sin(two_pi_over_rate * freq_l_hz * i + phase_l))
        rv = _clamp_pcm16(scale_r * math.sin(two_pi_over_rate * freq_r_hz * i + phase_r))
        interleaved.append(lv)
        interleaved.append(rv)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate_hz)
        wav.writeframes(_to_le_pcm16(interleaved))
    return path


def _write_antiphase_sine_wav(
    path: Path,
    *,
    rate_hz: int,
    frames: int,
    freq_hz: float,
    amp: float = 0.9,
) -> Path:
    """Write a stereo 16-bit PCM WAV where R is the exact sample negation of L."""
    two_pi_over_rate = 2.0 * math.pi / rate_hz
    scale = 32767.0 * amp
    interleaved = array("h")
    for i in range(frames):
        lv = _clamp_pcm16(scale * math.sin(two_pi_over_rate * freq_hz * i))
        rv = -lv
        interleaved.append(lv)
        interleaved.append(rv)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate_hz)
        wav.writeframes(_to_le_pcm16(interleaved))
    return path


def _write_long_periodic_mono_wav(
    path: Path,
    *,
    rate_hz: int = 16000,
    total_frames: int = 327680,
    freq_hz: float = 1000.0,
    amp: float = 0.85,
) -> Path:
    """Fast-write a long deterministic mono WAV by repeating an exact-period buffer."""
    # At 16000 Hz and 1000 Hz, 16 samples is one exact period; 4096 is 256 periods.
    chunk_frames = 4096
    two_pi_over_rate = 2.0 * math.pi / rate_hz
    scale = 32767.0 * amp
    chunk = array(
        "h",
        (_clamp_pcm16(scale * math.sin(two_pi_over_rate * freq_hz * i)) for i in range(chunk_frames)),
    )
    chunk_bytes = _to_le_pcm16(chunk)

    full_chunks, rem = divmod(total_frames, chunk_frames)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate_hz)
        for _ in range(full_chunks):
            wav.writeframes(chunk_bytes)
        if rem:
            wav.writeframes(chunk_bytes[: rem * 2])
    return path


def _tile_column_count(tile: SpectrogramTile, config: StftConfig) -> int:
    freq_bins = config.freq_bins
    if freq_bins <= 0 or len(tile.db_u8) % freq_bins != 0:
        raise AssertionError(
            f"Unexpected tile.db_u8 length {len(tile.db_u8)} for freq_bins={freq_bins}"
        )
    return len(tile.db_u8) // freq_bins


def _view_peak_row(view: SpectrogramView, width: int, height: int) -> int:
    """Return the row index y with highest mean intensity across the interior columns."""
    x_start = max(0, width // 4)
    x_end = max(x_start + 1, (3 * width) // 4)
    best_y = 0
    best_sum = -1
    data = view.db_u8
    for y in range(height):
        row_offset = y * width
        row_sum = sum(data[row_offset + x] for x in range(x_start, x_end))
        if row_sum > best_sum:
            best_sum = row_sum
            best_y = y
    return best_y


def _expected_row_for_hz(freq_hz: float, nyquist_hz: float, height: int) -> float:
    """Row mapping: y=0 is Nyquist, y=height-1 is 0 Hz."""
    return (1.0 - (freq_hz / nyquist_hz)) * (height - 1)


class _TempDirTestCase(unittest.TestCase):
    """Base test case storing temporary artifacts under test-output/p1-spectral-tests/."""

    def setUp(self) -> None:
        TEST_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.tmp_dir = Path(
            tempfile.mkdtemp(prefix=f"{self._testMethodName}-", dir=TEST_OUTPUT_ROOT)
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)


class TestTimeFrequencyAxisAndNyquist(_TempDirTestCase):
    """Test FrequencyBand, time/frame conversion, and SpectrogramTile axes."""

    def test_frequency_band_valid_and_nyquist_boundary(self) -> None:
        FrequencyBand(0.0, 8000.0).validate_for(16000)
        FrequencyBand(100.0, 3500.0).validate_for(16000)
        FrequencyBand(20.0, 22050.0).validate_for(44100)

    def test_frequency_band_rejects_invalid_values(self) -> None:
        invalid_bands: list[tuple[object, object, int]] = [
            (-1.0, 1000.0, 16000),
            (-0.001, 500.0, 16000),
            (1000.0, 1000.0, 16000),
            (2000.0, 1000.0, 16000),
            (float("nan"), 1000.0, 16000),
            (100.0, float("nan"), 16000),
            (0.0, float("inf"), 16000),
            (float("-inf"), 1000.0, 16000),
            (True, 1000.0, 16000),
            (0.0, True, 16000),
            (False, 1000.0, 16000),
            (100.0, 8000.1, 16000),
            (0.0, 22050.5, 44100),
        ]
        for low, high, rate_hz in invalid_bands:
            with self.subTest(low=low, high=high, rate_hz=rate_hz):
                with self.assertRaises(ValueError):
                    band = FrequencyBand(low, high)  # type: ignore[arg-type]
                    band.validate_for(rate_hz)

        valid_band = FrequencyBand(100.0, 1000.0)
        for bad_rate in (0, -16000, True, False):
            with self.subTest(bad_rate=bad_rate):
                with self.assertRaises(ValueError):
                    valid_band.validate_for(bad_rate)  # type: ignore[arg-type]

    def test_seconds_frame_roundtrip_and_clamping(self) -> None:
        rate_hz = 16000
        for frame in (0, 1, 256, 4000, 16000, 123456):
            secs = frame_to_seconds(frame, rate_hz)
            self.assertAlmostEqual(secs, frame / rate_hz, places=9)
            self.assertEqual(seconds_to_frame(secs, rate_hz), frame)

        # Clamping to [0, total_frames]
        self.assertEqual(seconds_to_frame(-2.5, rate_hz), 0)
        self.assertEqual(seconds_to_frame(-0.001, rate_hz, total_frames=1000), 0)
        self.assertEqual(seconds_to_frame(0.0, rate_hz, total_frames=1000), 0)
        self.assertEqual(seconds_to_frame(5.0, rate_hz, total_frames=1000), 1000)
        self.assertEqual(seconds_to_frame(0.025, rate_hz, total_frames=1000), 400)

        for bad_rate in (0, -8000, True):
            with self.subTest(bad_rate=bad_rate):
                with self.assertRaises(ValueError):
                    frame_to_seconds(100, bad_rate)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    seconds_to_frame(1.0, bad_rate)  # type: ignore[arg-type]

    def test_stft_config_freq_bins(self) -> None:
        default_cfg = StftConfig()
        self.assertEqual(default_cfg.fft_size, 2048)
        self.assertEqual(default_cfg.hop_size, 512)
        self.assertEqual(default_cfg.window, "hann")
        self.assertEqual(default_cfg.drange_db, 85.0)
        self.assertEqual(default_cfg.freq_bins, 1025)

        small_cfg = StftConfig(fft_size=512, hop_size=128)
        self.assertEqual(small_cfg.freq_bins, 257)

    def test_tile_axes_and_global_fft_grid_anchoring(self) -> None:
        rate_hz = 16000
        wav_path = _write_stereo_sine_wav(
            self.tmp_dir / "axis.wav",
            rate_hz=rate_hz,
            frames=16000,
            freq_l_hz=1000.0,
            freq_r_hz=2000.0,
        )
        config = StftConfig(fft_size=512, hop_size=128)

        tile_aligned = analyze_tile(
            wav_path,
            0,
            SampleSpan(0, 16000),
            config=config,
            level=0,
            tile_index=0,
            tile_columns=32,
        )
        self.assertEqual(tile_aligned.nyquist_hz, 8000.0)
        self.assertEqual(tile_aligned.stride_frames, 128)
        self.assertAlmostEqual(tile_aligned.bin_to_hz(0), 0.0, places=6)
        self.assertAlmostEqual(
            tile_aligned.bin_to_hz(config.freq_bins - 1),
            8000.0,
            places=6,
        )
        self.assertEqual(tile_aligned.hz_to_bin(0.0), 0)
        self.assertEqual(tile_aligned.hz_to_bin(8000.0), config.freq_bins - 1)
        self.assertEqual(tile_aligned.hz_to_bin(1000.0), round(1000.0 * 512 / rate_hz))

        with self.assertRaises(ValueError):
            tile_aligned.hz_to_bin(8000.1)
        with self.assertRaises(ValueError):
            tile_aligned.hz_to_bin(-1.0)

        num_cols_aligned = _tile_column_count(tile_aligned, config)
        self.assertGreater(num_cols_aligned, 1)
        for c in range(num_cols_aligned):
            self.assertEqual(tile_aligned.col_to_frame(c) % tile_aligned.stride_frames, 0)
            if c > 0:
                self.assertEqual(
                    tile_aligned.col_to_frame(c) - tile_aligned.col_to_frame(c - 1),
                    tile_aligned.stride_frames,
                )

        # Shift span by a non-multiple of hop_size (37 frames): columns must still
        # land on exact k * stride_frames global grid positions.
        tile_shifted = analyze_tile(
            wav_path,
            0,
            SampleSpan(37, 16000),
            config=config,
            level=0,
            tile_index=0,
            tile_columns=32,
        )
        num_cols_shifted = _tile_column_count(tile_shifted, config)
        self.assertGreater(num_cols_shifted, 1)
        for c in range(num_cols_shifted):
            self.assertEqual(tile_shifted.col_to_frame(c) % tile_shifted.stride_frames, 0)

        # Also verify global grid anchoring at a coarser level (level=1).
        tile_coarse = analyze_tile(
            wav_path,
            0,
            SampleSpan(53, 16000),
            config=config,
            level=1,
            tile_index=0,
            tile_columns=32,
        )
        self.assertGreater(tile_coarse.stride_frames, tile_aligned.stride_frames)
        num_cols_coarse = _tile_column_count(tile_coarse, config)
        self.assertGreater(num_cols_coarse, 0)
        for c in range(num_cols_coarse):
            self.assertEqual(tile_coarse.col_to_frame(c) % tile_coarse.stride_frames, 0)


class TestIndependentStereoChannels(_TempDirTestCase):
    """Test independent L/R spectral analysis and vertical frequency orientation."""

    def test_two_independent_tones_l_vs_r(self) -> None:
        rate_hz = 16000
        frames = 16000
        wav_path = _write_stereo_sine_wav(
            self.tmp_dir / "two_tones.wav",
            rate_hz=rate_hz,
            frames=frames,
            freq_l_hz=1000.0,
            freq_r_hz=3500.0,
        )
        config = StftConfig(fft_size=1024, hop_size=256)
        span = SampleSpan(0, frames)

        tile_l = analyze_tile(wav_path, 0, span, config=config, level=0, tile_index=0)
        tile_r = analyze_tile(wav_path, 1, span, config=config, level=0, tile_index=0)

        cols_l = _tile_column_count(tile_l, config)
        cols_r = _tile_column_count(tile_r, config)
        mid_l = cols_l // 2
        mid_r = cols_r // 2

        bin_1000 = tile_l.hz_to_bin(1000.0)
        bin_3500 = tile_l.hz_to_bin(3500.0)

        peak_l = max(range(config.freq_bins), key=lambda b: tile_l.db_at(mid_l, b))
        peak_r = max(range(config.freq_bins), key=lambda b: tile_r.db_at(mid_r, b))

        self.assertLessEqual(abs(peak_l - bin_1000), 1)
        self.assertGreaterEqual(
            tile_l.db_at(mid_l, peak_l) - tile_l.db_at(mid_l, bin_3500),
            30.0,
        )

        self.assertLessEqual(abs(peak_r - bin_3500), 1)
        self.assertGreaterEqual(
            tile_r.db_at(mid_r, peak_r) - tile_r.db_at(mid_r, bin_1000),
            30.0,
        )

        # Verify render_view vertical orientation: y=0 is Nyquist, y=height-1 is 0 Hz.
        width, height = 64, 128
        cache = SpectrogramCache(max_bytes=8 * 1024 * 1024)
        view_l = cache.render_view(wav_path, 0, span, width, height, config=config)
        view_r = cache.render_view(wav_path, 1, span, width, height, config=config)

        self.assertEqual(view_l.nyquist_hz, 8000.0)
        self.assertEqual(view_r.nyquist_hz, 8000.0)
        self.assertEqual(len(view_l.db_u8), width * height)
        self.assertEqual(len(view_r.db_u8), width * height)

        peak_y_l = _view_peak_row(view_l, width, height)
        peak_y_r = _view_peak_row(view_r, width, height)
        expected_y_l = _expected_row_for_hz(1000.0, view_l.nyquist_hz, height)
        expected_y_r = _expected_row_for_hz(3500.0, view_r.nyquist_hz, height)

        self.assertLessEqual(abs(peak_y_l - expected_y_l), 3.0)
        self.assertLessEqual(abs(peak_y_r - expected_y_r), 3.0)
        # Higher frequency (3500 Hz) must appear above lower frequency (1000 Hz).
        self.assertLess(peak_y_r, peak_y_l)


class TestAntiphaseChannels(_TempDirTestCase):
    """Test antiphase stereo (L = -R) never cancels via accidental mono downmix."""

    def test_antiphase_both_channels_retain_full_energy(self) -> None:
        rate_hz = 16000
        frames = 16000
        wav_path = _write_antiphase_sine_wav(
            self.tmp_dir / "antiphase.wav",
            rate_hz=rate_hz,
            frames=frames,
            freq_hz=1500.0,
            amp=0.95,
        )
        config = StftConfig(fft_size=1024, hop_size=256)
        span = SampleSpan(0, frames)

        tile_l = analyze_tile(wav_path, 0, span, config=config, level=0, tile_index=0)
        tile_r = analyze_tile(wav_path, 1, span, config=config, level=0, tile_index=0)

        mid_l = _tile_column_count(tile_l, config) // 2
        mid_r = _tile_column_count(tile_r, config) // 2
        bin_1500 = tile_l.hz_to_bin(1500.0)
        bin_4000 = tile_l.hz_to_bin(4000.0)

        peak_l = max(range(config.freq_bins), key=lambda b: tile_l.db_at(mid_l, b))
        peak_r = max(range(config.freq_bins), key=lambda b: tile_r.db_at(mid_r, b))

        self.assertLessEqual(abs(peak_l - bin_1500), 1)
        self.assertLessEqual(abs(peak_r - bin_1500), 1)

        db_l = tile_l.db_at(mid_l, peak_l)
        db_r = tile_r.db_at(mid_r, peak_r)

        # Strong near-0 dB energy in both channels, matching within 1 dB.
        self.assertGreater(db_l, -8.0)
        self.assertGreater(db_r, -8.0)
        self.assertLess(abs(db_l - db_r), 1.0)
        self.assertGreater(db_l - tile_l.db_at(mid_l, bin_4000), 30.0)
        self.assertGreater(db_r - tile_r.db_at(mid_r, bin_4000), 30.0)


class TestTileCacheAndLruQuota(_TempDirTestCase):
    """Test overlapping-area tile reuse, LRU eviction, and cache management."""

    def test_pan_reuses_overlapping_tiles_and_identical_render_hits_all(self) -> None:
        rate_hz = 16000
        frames = 64000
        wav_path = _write_stereo_sine_wav(
            self.tmp_dir / "pan_cache.wav",
            rate_hz=rate_hz,
            frames=frames,
            freq_l_hz=1200.0,
            freq_r_hz=2400.0,
        )
        config = StftConfig(fft_size=512, hop_size=128)
        cache = SpectrogramCache(max_bytes=16 * 1024 * 1024, tile_columns=32)

        # 32768 frames / 128 hop = 256 columns -> level 0, 8 tiles of 32 columns each.
        span1 = SampleSpan(0, 32768)
        view1 = cache.render_view(wav_path, 0, span1, width=256, height=64, config=config)
        self.assertGreater(view1.tiles_missed, 0)
        self.assertEqual(view1.tiles_hit, 0)
        self.assertEqual(cache.misses, view1.tiles_missed)
        self.assertGreater(cache.entry_count, 0)
        self.assertGreater(cache.current_bytes, 0)

        # Identical render must hit every tile with zero misses.
        view_same = cache.render_view(wav_path, 0, span1, width=256, height=64, config=config)
        self.assertEqual(view_same.tiles_missed, 0)
        self.assertGreater(view_same.tiles_hit, 0)
        self.assertEqual(view_same.db_u8, view1.db_u8)

        # Pan by 25% (8192 frames = 2 tiles) -> overlaps 75% of the first view.
        span2 = SampleSpan(8192, 40960)
        view2 = cache.render_view(wav_path, 0, span2, width=256, height=64, config=config)
        self.assertGreater(view2.tiles_hit, 0)
        self.assertLess(view2.tiles_missed, view1.tiles_missed)

    def test_lru_quota_eviction_and_invalidation(self) -> None:
        rate_hz = 16000
        frames = 40960
        wav_a = _write_stereo_sine_wav(
            self.tmp_dir / "quota_a.wav",
            rate_hz=rate_hz,
            frames=frames,
            freq_l_hz=1000.0,
            freq_r_hz=2000.0,
        )
        wav_b = _write_stereo_sine_wav(
            self.tmp_dir / "quota_b.wav",
            rate_hz=rate_hz,
            frames=frames,
            freq_l_hz=1500.0,
            freq_r_hz=3000.0,
        )
        config = StftConfig(fft_size=512, hop_size=128)
        tile_frames = 32 * config.hop_size  # 4096 frames per tile

        # Measure exact memory footprint of a single cached tile.
        probe_cache = SpectrogramCache(max_bytes=16 * 1024 * 1024, tile_columns=32)
        probe_cache.render_view(
            wav_a, 0, SampleSpan(0, tile_frames), width=32, height=64, config=config
        )
        self.assertGreater(probe_cache.entry_count, 0)
        single_tile_bytes = probe_cache.current_bytes // probe_cache.entry_count
        self.assertGreater(single_tile_bytes, 0)

        # Allow at most 2 tiles in the small LRU cache.
        max_bytes = single_tile_bytes * 2
        small_cache = SpectrogramCache(max_bytes=max_bytes, tile_columns=32)

        spans = [SampleSpan(i * tile_frames, (i + 1) * tile_frames) for i in range(6)]
        for span in spans:
            small_cache.render_view(wav_a, 0, span, width=32, height=64, config=config)
            self.assertLessEqual(small_cache.current_bytes, max_bytes)
            self.assertLessEqual(small_cache.entry_count, 2)

        # Explicit LRU order check on a fresh 2-tile cache.
        lru_cache = SpectrogramCache(max_bytes=max_bytes, tile_columns=32)
        lru_cache.render_view(wav_a, 0, spans[0], width=32, height=64, config=config)
        lru_cache.render_view(wav_a, 0, spans[1], width=32, height=64, config=config)
        # Touch spans[0] so spans[1] becomes least recently used.
        touch0 = lru_cache.render_view(wav_a, 0, spans[0], width=32, height=64, config=config)
        self.assertEqual(touch0.tiles_missed, 0)
        self.assertGreater(touch0.tiles_hit, 0)

        # Insert spans[2] -> must evict spans[1] while retaining spans[0].
        lru_cache.render_view(wav_a, 0, spans[2], width=32, height=64, config=config)
        self.assertLessEqual(lru_cache.current_bytes, max_bytes)

        check0 = lru_cache.render_view(wav_a, 0, spans[0], width=32, height=64, config=config)
        self.assertEqual(check0.tiles_missed, 0)
        check1 = lru_cache.render_view(wav_a, 0, spans[1], width=32, height=64, config=config)
        self.assertGreater(check1.tiles_missed, 0)

        # invalidate_path removes only target file; clear removes everything.
        multi_cache = SpectrogramCache(max_bytes=16 * 1024 * 1024, tile_columns=32)
        multi_cache.render_view(wav_a, 0, spans[0], width=32, height=64, config=config)
        multi_cache.render_view(wav_b, 0, spans[0], width=32, height=64, config=config)
        self.assertGreaterEqual(multi_cache.entry_count, 2)

        multi_cache.invalidate_path(wav_a)
        after_inv_b = multi_cache.render_view(wav_b, 0, spans[0], width=32, height=64, config=config)
        self.assertEqual(after_inv_b.tiles_missed, 0)
        after_inv_a = multi_cache.render_view(wav_a, 0, spans[0], width=32, height=64, config=config)
        self.assertGreater(after_inv_a.tiles_missed, 0)

        multi_cache.clear()
        self.assertEqual(multi_cache.entry_count, 0)
        self.assertEqual(multi_cache.current_bytes, 0)


class TestPaletteIndependence(_TempDirTestCase):
    """Test PPM palette rendering without recomputing FFTs."""

    def test_palettes_render_valid_distinct_ppm_without_cache_misses(self) -> None:
        for name in ("inferno", "viridis", "grayscale"):
            self.assertIn(name, PALETTES)

        wav_path = _write_stereo_sine_wav(
            self.tmp_dir / "palette.wav",
            rate_hz=16000,
            frames=16000,
            freq_l_hz=1000.0,
            freq_r_hz=3000.0,
        )
        config = StftConfig(fft_size=512, hop_size=128)
        cache = SpectrogramCache(max_bytes=8 * 1024 * 1024)

        width, height = 64, 48
        view = cache.render_view(
            wav_path, 0, SampleSpan(0, 16000), width=width, height=height, config=config
        )
        misses_before = cache.misses
        hits_before = cache.hits

        expected_header = f"P6\n{width} {height}\n255\n".encode("ascii")
        expected_len = len(expected_header) + 3 * width * height

        rendered: dict[str, bytes] = {}
        for palette in ("inferno", "viridis", "grayscale"):
            ppm = render_ppm(view, palette=palette)
            self.assertTrue(ppm.startswith(expected_header))
            self.assertEqual(len(ppm), expected_len)
            rendered[palette] = ppm

        self.assertNotEqual(rendered["inferno"], rendered["viridis"])
        self.assertNotEqual(rendered["viridis"], rendered["grayscale"])
        self.assertNotEqual(rendered["inferno"], rendered["grayscale"])

        # Palette swaps operate on view.db_u8 only — zero FFT/cache recomputation.
        self.assertEqual(cache.misses, misses_before)
        self.assertEqual(cache.hits, hits_before)

        with self.assertRaises((ValueError, KeyError)):
            render_ppm(view, palette="nonexistent_palette")


class TestExternalModificationInvalidation(_TempDirTestCase):
    """Test automatic cache invalidation when source WAV is modified externally."""

    def test_external_rewrite_invalidates_stale_tiles_and_updates_peak(self) -> None:
        rate_hz = 16000
        wav_path = self.tmp_dir / "mutable.wav"
        _write_stereo_sine_wav(
            wav_path,
            rate_hz=rate_hz,
            frames=16000,
            freq_l_hz=1000.0,
            freq_r_hz=1000.0,
        )
        fp_before = SourceFingerprint.from_path(wav_path)

        config = StftConfig(fft_size=1024, hop_size=256)
        cache = SpectrogramCache(max_bytes=8 * 1024 * 1024)
        span = SampleSpan(0, 16000)
        width, height = 64, 128

        view1 = cache.render_view(wav_path, 0, span, width=width, height=height, config=config)
        self.assertGreater(view1.tiles_missed, 0)
        peak_y_1 = _view_peak_row(view1, width, height)
        self.assertLessEqual(
            abs(peak_y_1 - _expected_row_for_hz(1000.0, view1.nyquist_hz, height)),
            3.0,
        )

        # Unmodified second render hits cache completely.
        view2 = cache.render_view(wav_path, 0, span, width=width, height=height, config=config)
        self.assertEqual(view2.tiles_missed, 0)
        self.assertGreater(view2.tiles_hit, 0)

        # Externally overwrite WAV with 3000 Hz tone, different frame count/size, and bumped mtime_ns.
        stat_before = wav_path.stat()
        _write_stereo_sine_wav(
            wav_path,
            rate_hz=rate_hz,
            frames=16400,
            freq_l_hz=3000.0,
            freq_r_hz=3000.0,
        )
        new_mtime_ns = stat_before.st_mtime_ns + 2_000_000_000
        os.utime(wav_path, ns=(stat_before.st_atime_ns, new_mtime_ns))

        fp_after = SourceFingerprint.from_path(wav_path)
        self.assertNotEqual(fp_before, fp_after)

        # Rendering the same span must detect the fingerprint change and recompute.
        view3 = cache.render_view(wav_path, 0, span, width=width, height=height, config=config)
        self.assertGreater(view3.tiles_missed, 0)
        peak_y_3 = _view_peak_row(view3, width, height)
        self.assertLessEqual(
            abs(peak_y_3 - _expected_row_for_hz(3000.0, view3.nyquist_hz, height)),
            3.0,
        )
        # 3000 Hz is higher than 1000 Hz, so its row must move closer to y=0.
        self.assertLess(peak_y_3, peak_y_1)


class TestResolutionLevelsAndBoundedReads(_TempDirTestCase):
    """Test multi-resolution level selection and bounded chunked reads."""

    def test_choose_level_scales_monotonically_with_span(self) -> None:
        hop_size = 512
        target_width = 256

        l0 = choose_level(hop_size * 64, target_width, hop_size)
        l1 = choose_level(hop_size * target_width * 2, target_width, hop_size)
        l2 = choose_level(hop_size * target_width * 8, target_width, hop_size)
        l3 = choose_level(hop_size * target_width * 32, target_width, hop_size)

        self.assertEqual(l0, 0)
        self.assertLessEqual(l0, l1)
        self.assertLessEqual(l1, l2)
        self.assertLessEqual(l2, l3)
        self.assertGreater(l3, l0)

    def test_coarse_level_render_reads_bounded_chunks(self) -> None:
        rate_hz = 16000
        total_frames = DEFAULT_BLOCK_FRAMES * 5  # 327,680 frames (~20.48 s)
        wav_path = _write_long_periodic_mono_wav(
            self.tmp_dir / "long_coarse.wav",
            rate_hz=rate_hz,
            total_frames=total_frames,
            freq_hz=1000.0,
        )

        config = StftConfig(fft_size=512, hop_size=128)
        width, height = 64, 64
        coarse_level = choose_level(total_frames, width, config.hop_size)
        self.assertGreater(coarse_level, 0)

        # Confirm that at this coarse level, stride_frames exceeds fft_size.
        sample_tile = analyze_tile(
            wav_path,
            0,
            SampleSpan(0, total_frames),
            config=config,
            level=coarse_level,
            tile_index=0,
            tile_columns=DEFAULT_TILE_COLUMNS,
        )
        self.assertGreater(sample_tile.stride_frames, config.fft_size)

        # Instrument wave.Wave_read.readframes while rendering full-file view.
        orig_readframes = wave.Wave_read.readframes
        read_sizes: list[int] = []

        def tracking_readframes(self_wav: wave.Wave_read, nframes: int) -> bytes:
            read_sizes.append(nframes)
            return orig_readframes(self_wav, nframes)

        cache = SpectrogramCache(max_bytes=8 * 1024 * 1024)
        with mock.patch.object(wave.Wave_read, "readframes", tracking_readframes):
            view = cache.render_view(
                wav_path,
                0,
                SampleSpan(0, total_frames),
                width=width,
                height=height,
                config=config,
            )

        self.assertEqual(len(view.db_u8), width * height)
        self.assertGreater(len(read_sizes), 0)
        # Never loads the entire multi-block WAV in a single read.
        self.assertLess(max(read_sizes), total_frames)
        self.assertLessEqual(max(read_sizes), DEFAULT_BLOCK_FRAMES)
        # At a coarse level where stride > fft_size, total frames read is strictly bounded.
        self.assertLess(sum(read_sizes), total_frames)


if __name__ == "__main__":
    unittest.main()
