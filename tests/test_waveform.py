"""Tests for pure-Python min/max waveform engine, peak tile cache, and PPM renderer."""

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

TEST_OUTPUT_ROOT = REPO_ROOT / "test-output" / "p1-waveform-tests"

from oar.timeline import SampleSpan  # noqa: E402
from oar.waveform import (  # noqa: E402
    DEFAULT_PEAK_BLOCK_FRAMES,
    WaveformCache,
    WaveformCancelled,
    WaveformView,
    choose_bucket_frames,
    compute_minmax_columns,
    render_waveform_ppm,
)


def _to_le_pcm16(samples: array) -> bytes:
    out = array("h", samples)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def _write_mono_wav(path: Path, samples: list[int] | array, rate_hz: int = 16000) -> Path:
    arr = samples if isinstance(samples, array) else array("h", samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate_hz)
        wav.writeframes(_to_le_pcm16(arr))
    return path


def _write_stereo_wav(
    path: Path,
    left: list[int] | array,
    right: list[int] | array,
    rate_hz: int = 16000,
) -> Path:
    assert len(left) == len(right)
    interleaved = array("h")
    for lv, rv in zip(left, right):
        interleaved.append(lv)
        interleaved.append(rv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate_hz)
        wav.writeframes(_to_le_pcm16(interleaved))
    return path


def _parse_ppm(data: bytes) -> tuple[int, int, bytes]:
    parts = data.split(b"\n", 3)
    assert len(parts) == 4, "Invalid PPM header"
    assert parts[0] == b"P6", f"Expected P6 magic, got {parts[0]!r}"
    dims = parts[1].decode("ascii").split()
    assert len(dims) == 2
    width, height = int(dims[0]), int(dims[1])
    assert parts[2] == b"255"
    return width, height, parts[3]


class WaveformEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        TEST_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.tmp_dir = Path(tempfile.mkdtemp(dir=TEST_OUTPUT_ROOT))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        if TEST_OUTPUT_ROOT.exists():
            try:
                TEST_OUTPUT_ROOT.rmdir()
            except OSError:
                pass

    def test_single_sample_impulse_visibility_overview_and_magnification(self) -> None:
        total_frames = 20000
        mid_frame = 10000
        end_frame = 19950
        samples = [0] * total_frames
        samples[mid_frame] = 30000
        samples[end_frame] = -30000
        wav_path = _write_mono_wav(self.tmp_dir / "impulses.wav", samples)

        span_full = SampleSpan(0, total_frames)
        width_coarse = 100
        expected_mid_x = (mid_frame * width_coarse) // total_frames
        expected_end_x = (end_frame * width_coarse) // total_frames

        # Direct computation (coarse overview)
        direct_view = compute_minmax_columns(wav_path, 0, span_full, width_coarse)
        self.assertEqual(len(direct_view.mins), width_coarse)
        self.assertEqual(len(direct_view.maxs), width_coarse)
        self.assertEqual(direct_view.maxs[expected_mid_x], 30000)
        self.assertEqual(direct_view.mins[expected_end_x], -30000)

        # Cached coarse overview (bucket_frames > 1)
        cache = WaveformCache(tile_buckets=64)
        self.assertGreater(choose_bucket_frames(total_frames, width_coarse), 1)
        cached_view = cache.render_view(wav_path, 0, span_full, width_coarse)
        self.assertEqual(cached_view.maxs[expected_mid_x], 30000)
        self.assertEqual(cached_view.mins[expected_end_x], -30000)

        # High magnification around middle impulse (span.frames < width)
        zoom_span = SampleSpan(mid_frame - 5, mid_frame + 5)
        zoom_width = 100
        expected_zoom_x = (5 * zoom_width) // zoom_span.frames

        direct_zoom = compute_minmax_columns(wav_path, 0, zoom_span, zoom_width)
        self.assertEqual(direct_zoom.maxs[expected_zoom_x], 30000)
        self.assertEqual(max(direct_zoom.maxs), 30000)

        cached_zoom = cache.render_view(wav_path, 0, zoom_span, zoom_width)
        self.assertEqual(cached_zoom.maxs[expected_zoom_x], 30000)
        self.assertEqual(max(cached_zoom.maxs), 30000)

        # High magnification around negative impulse near end
        end_span = SampleSpan(end_frame - 4, end_frame + 6)
        end_zoom = cache.render_view(wav_path, 0, end_span, 80)
        self.assertEqual(min(end_zoom.mins), -30000)

    def test_antiphase_stereo_channel_isolation_and_polarity(self) -> None:
        rate_hz = 16000
        frames = 4096
        left = [
            int(round(28000.0 * math.sin(2.0 * math.pi * 220.0 * i / rate_hz)))
            for i in range(frames)
        ]
        # Asymmetric peak to prove polarity inversion (min_R == -max_L, max_R == -min_L)
        left[100] = 31000
        left[101] = -12000
        right = [-v for v in left]

        wav_path = _write_stereo_wav(self.tmp_dir / "antiphase.wav", left, right, rate_hz=rate_hz)
        span = SampleSpan(0, frames)
        width = 128

        # Direct computation
        view_l = compute_minmax_columns(wav_path, 0, span, width)
        view_r = compute_minmax_columns(wav_path, 1, span, width)
        self.assertGreater(max(view_l.maxs), 27000)
        self.assertGreater(max(view_r.maxs), 27000)
        self.assertEqual(view_r.mins, tuple(-v for v in view_l.maxs))
        self.assertEqual(view_r.maxs, tuple(-v for v in view_l.mins))

        # Cached computation
        cache = WaveformCache(tile_buckets=64)
        c_view_l = cache.render_view(wav_path, 0, span, width)
        c_view_r = cache.render_view(wav_path, 1, span, width)
        self.assertEqual(c_view_r.mins, tuple(-v for v in c_view_l.maxs))
        self.assertEqual(c_view_r.maxs, tuple(-v for v in c_view_l.mins))
        self.assertGreater(max(c_view_r.maxs), 27000)

    def test_short_file_min_width_and_high_magnification(self) -> None:
        samples = [100, -5000, 12000, -32768, 32767]
        wav_path = _write_mono_wav(self.tmp_dir / "short.wav", samples)
        span = SampleSpan(0, len(samples))

        # Minimum width = 1
        w1 = compute_minmax_columns(wav_path, 0, span, 1)
        self.assertEqual(w1.width, 1)
        self.assertEqual(w1.mins, (-32768,))
        self.assertEqual(w1.maxs, (32767,))

        cache = WaveformCache()
        cw1 = cache.render_view(wav_path, 0, span, 1)
        self.assertEqual(cw1.mins, (-32768,))
        self.assertEqual(cw1.maxs, (32767,))

        # High magnification: 5 frames stretched across 25 columns
        w25 = compute_minmax_columns(wav_path, 0, span, 25)
        cw25 = cache.render_view(wav_path, 0, span, 25)
        self.assertEqual(len(w25.mins), 25)
        self.assertEqual(len(w25.maxs), 25)
        self.assertEqual(w25.mins, cw25.mins)
        self.assertEqual(w25.maxs, cw25.maxs)
        # All original sample peaks appear and no blank sentinel gaps exist
        self.assertEqual(min(w25.mins), -32768)
        self.assertEqual(max(w25.maxs), 32767)
        for lo, hi in zip(w25.mins, w25.maxs):
            self.assertLessEqual(lo, hi)
            self.assertGreaterEqual(lo, -32768)
            self.assertLessEqual(hi, 32767)

        # Single-frame span across multiple columns
        one_frame = cache.render_view(wav_path, 0, SampleSpan(2, 3), 10)
        self.assertEqual(one_frame.mins, (12000,) * 10)
        self.assertEqual(one_frame.maxs, (12000,) * 10)

    def test_overlapping_pan_cache_hits_and_lru_quota(self) -> None:
        frames = 16384
        samples = [((i * 17) % 20000) - 10000 for i in range(frames)]
        wav_path = _write_mono_wav(self.tmp_dir / "pan.wav", samples)

        # Peak quota accounts for Python tuples and integers, not PCM16 payload.
        # With span_frames=4096, width=256 -> bucket_frames = 4096 // 1024 = 4
        # tile_span_frames = 64 * 4 = 256 frames -> 16 tiles per viewport
        cache = WaveformCache(max_bytes=256 * 1024, tile_buckets=64)

        span_a = SampleSpan(0, 4096)
        view_a = cache.render_view(wav_path, 0, span_a, 256)
        self.assertEqual(view_a.tiles_hit, 0)
        self.assertGreater(view_a.tiles_missed, 0)

        # Identical render hits all tiles
        view_a2 = cache.render_view(wav_path, 0, span_a, 256)
        self.assertEqual(view_a2.tiles_missed, 0)
        self.assertEqual(view_a2.tiles_hit, view_a.tiles_missed)
        self.assertEqual(view_a2.mins, view_a.mins)
        self.assertEqual(view_a2.maxs, view_a.maxs)

        # Overlapping pan shifts by half the viewport (2048 frames) -> half tiles hit!
        span_b = SampleSpan(2048, 6144)
        view_b = cache.render_view(wav_path, 0, span_b, 256)
        self.assertGreater(view_b.tiles_hit, 0)
        self.assertGreater(view_b.tiles_missed, 0)

        # Cap at four conservatively sized tiles.
        tile, _ = cache.get_or_compute_tile(wav_path, 0, 4, 0)
        quota = tile.nbytes * 4
        small_cache = WaveformCache(max_bytes=quota, tile_buckets=64)
        small_cache.render_view(wav_path, 0, SampleSpan(0, 4096), 256)
        self.assertLessEqual(small_cache.current_bytes, quota)
        self.assertLessEqual(small_cache.entry_count, 4)

        # Re-requesting the earliest tile (tile 0) must miss because it was evicted
        _, was_hit = small_cache.get_or_compute_tile(wav_path, 0, 4, 0)
        self.assertFalse(was_hit)
        self.assertLessEqual(small_cache.current_bytes, quota)

    def test_external_file_modification_invalidates_cache(self) -> None:
        wav_path = _write_mono_wav(self.tmp_dir / "mutating.wav", [1000] * 1024)
        cache = WaveformCache(tile_buckets=64)

        v1 = cache.render_view(wav_path, 0, SampleSpan(0, 1024), 64)
        self.assertEqual(max(v1.maxs), 1000)
        self.assertGreater(cache.entry_count, 0)

        # Modify file externally with different content and ensure mtime_ns/size changes
        _write_mono_wav(wav_path, [22000] * 1280)
        st = os.stat(wav_path)
        os.utime(wav_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

        v2 = cache.render_view(wav_path, 0, SampleSpan(0, 1024), 64)
        self.assertEqual(v2.tiles_hit, 0)
        self.assertGreater(v2.tiles_missed, 0)
        self.assertEqual(max(v2.maxs), 22000)

    def test_cooperative_cancellation(self) -> None:
        wav_path = _write_mono_wav(self.tmp_dir / "cancel.wav", [500] * 4096)

        # Cancel after 2 checks during direct block streaming
        calls_direct = 0

        def cancel_after_two() -> bool:
            nonlocal calls_direct
            calls_direct += 1
            return calls_direct >= 3

        with self.assertRaises(WaveformCancelled):
            compute_minmax_columns(
                wav_path,
                0,
                SampleSpan(0, 4096),
                64,
                block_frames=256,
                is_cancelled=cancel_after_two,
            )

        # Cancel mid-render in WaveformCache
        calls_cache = 0

        def cancel_cache() -> bool:
            nonlocal calls_cache
            calls_cache += 1
            return calls_cache >= 4

        cache = WaveformCache(tile_buckets=64, block_frames=256)
        with self.assertRaises(WaveformCancelled):
            cache.render_view(
                wav_path,
                0,
                SampleSpan(0, 4096),
                64,
                is_cancelled=cancel_cache,
            )

    def test_bounded_reads_via_readframes_spy(self) -> None:
        total_frames = 20000
        wav_path = _write_mono_wav(self.tmp_dir / "bounded.wav", [1234] * total_frames)
        block_limit = 512
        sub_span = SampleSpan(5000, 7000)

        read_sizes: list[int] = []
        orig_readframes = wave.Wave_read.readframes

        def spy_readframes(self_wav: wave.Wave_read, nframes: int) -> bytes:
            read_sizes.append(nframes)
            return orig_readframes(self_wav, nframes)

        with mock.patch.object(wave.Wave_read, "readframes", spy_readframes):
            compute_minmax_columns(
                wav_path,
                0,
                sub_span,
                100,
                block_frames=block_limit,
            )

        self.assertTrue(read_sizes)
        self.assertLessEqual(max(read_sizes), block_limit)
        self.assertEqual(sum(read_sizes), sub_span.frames)

        # Also verify bounded reads in WaveformCache
        read_sizes.clear()
        cache = WaveformCache(tile_buckets=64, block_frames=block_limit)
        with mock.patch.object(wave.Wave_read, "readframes", spy_readframes):
            cache.render_view(wav_path, 0, sub_span, 100)

        self.assertTrue(read_sizes)
        self.assertLessEqual(max(read_sizes), block_limit)
        self.assertLess(sum(read_sizes), total_frames)

    def test_render_waveform_ppm_and_vertical_zoom_without_cache_misses(self) -> None:
        frames = 2048
        samples = [0] * frames
        # Put a moderate amplitude region (8192 = 25% FS) and a single-sample impulse
        for i in range(400, 800):
            samples[i] = 8192 if (i % 2 == 0) else -8192
        samples[1500] = 30000
        wav_path = _write_mono_wav(self.tmp_dir / "ppm.wav", samples)

        cache = WaveformCache(tile_buckets=64)
        view = cache.render_view(wav_path, 0, SampleSpan(0, frames), 128)
        misses_after_view = cache.misses
        self.assertGreater(misses_after_view, 0)

        bg = (16, 24, 32)
        wave_col = (140, 225, 207)
        axis_col = (42, 62, 74)
        height = 101

        ppm_1x = render_waveform_ppm(
            view,
            height,
            vertical_gain=1.0,
            bg_rgb=bg,
            wave_rgb=wave_col,
            axis_rgb=axis_col,
        )
        ppm_2x = render_waveform_ppm(
            view,
            height,
            vertical_gain=2.0,
            bg_rgb=bg,
            wave_rgb=wave_col,
            axis_rgb=axis_col,
        )

        # Vertical zoom must NEVER trigger cache recomputation
        self.assertEqual(cache.misses, misses_after_view)

        w1, h1, rgb1 = _parse_ppm(ppm_1x)
        w2, h2, rgb2 = _parse_ppm(ppm_2x)
        self.assertEqual((w1, h1), (128, height))
        self.assertEqual((w2, h2), (128, height))
        self.assertEqual(len(rgb1), 128 * height * 3)
        self.assertEqual(len(rgb2), 128 * height * 3)

        def count_wave_pixels(rgb: bytes) -> int:
            target = bytes(wave_col)
            return sum(1 for i in range(0, len(rgb), 3) if rgb[i : i + 3] == target)

        # 2x vertical gain draws strictly more waveform pixels for the 25% FS region
        self.assertGreater(count_wave_pixels(rgb2), count_wave_pixels(rgb1))

        # Verify single-sample impulse column at x = (1500 * 128) // 2048 has wave pixel near top
        impulse_x = (1500 * 128) // frames
        row_stride = 128 * 3
        impulse_ys = [
            y
            for y in range(height)
            if rgb1[y * row_stride + impulse_x * 3 : y * row_stride + impulse_x * 3 + 3]
            == bytes(wave_col)
        ]
        self.assertTrue(impulse_ys)
        self.assertLess(min(impulse_ys), 10)

        # Sanity check DEFAULT_PEAK_BLOCK_FRAMES constant
        self.assertEqual(DEFAULT_PEAK_BLOCK_FRAMES, 256)


if __name__ == "__main__":
    unittest.main()
