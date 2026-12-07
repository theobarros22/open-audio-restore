"""Headless tests for Studio zoom, pan, and frame-anchored selection math."""
from __future__ import annotations

import unittest

from oar.timeline import SampleSpan
import studio


class TestStudioNavigationMath(unittest.TestCase):
    def test_selection_stays_anchored_to_same_frames_across_zoom_and_pan(self) -> None:
        total = 48000 * 60  # 1 minute @ 48 kHz
        full = SampleSpan(0, total)
        sel = SampleSpan(48000 * 12 + 123, 48000 * 15 + 456)

        # Full view pixel coordinates
        x0_full, x1_full = studio.selection_pixels(sel, full, studio.WIDTH)
        self.assertGreater(x1_full, x0_full)

        # Zoom in 4x around selection center
        center = (sel.start_frame + sel.end_frame) // 2
        zoomed = studio.zoom_span(full, total, factor=4.0, anchor_frame=center, min_frames=2048)
        self.assertEqual(zoomed.frames, total // 4)
        self.assertLessEqual(zoomed.start_frame, sel.start_frame)
        self.assertGreaterEqual(zoomed.end_frame, sel.end_frame)

        # Mapping back from zoomed pixels recovers the same frame positions (within 1 pixel quantum)
        x0_zoom, x1_zoom = studio.selection_pixels(sel, zoomed, studio.WIDTH)
        self.assertGreater(x1_zoom - x0_zoom, (x1_full - x0_full) * 3.5)
        frame_quantum = zoomed.frames / studio.WIDTH
        self.assertAlmostEqual(
            studio.pixel_to_frame(x0_zoom, studio.WIDTH, zoomed),
            sel.start_frame,
            delta=frame_quantum,
        )
        self.assertAlmostEqual(
            studio.pixel_to_frame(x1_zoom, studio.WIDTH, zoomed),
            sel.end_frame,
            delta=frame_quantum,
        )

        # Pan right so selection partially clips, then completely leaves view
        panned_partial = studio.pan_span(zoomed, total, sel.start_frame - zoomed.start_frame + 48000)
        self.assertEqual(panned_partial.frames, zoomed.frames)
        px_partial = studio.selection_pixels(sel, panned_partial, studio.WIDTH)
        self.assertIsNotNone(px_partial)
        self.assertEqual(px_partial[0], 0.0)
        self.assertGreater(px_partial[1], 0.0)

        panned_away = studio.pan_span(zoomed, total, total)
        self.assertEqual(panned_away.end_frame, total)
        self.assertIsNone(studio.selection_pixels(sel, panned_away, studio.WIDTH))

    def test_zoom_and_pan_clamping_and_validation(self) -> None:
        total = 16000 * 10
        full = SampleSpan(0, total)
        min_f = studio.min_view_frames(16000, total)
        self.assertEqual(min_f, 2048)

        # Extreme zoom-in clamps to min_frames
        tight = studio.zoom_span(full, total, factor=10000.0, anchor_frame=50000, min_frames=min_f)
        self.assertEqual(tight.frames, min_f)
        self.assertGreaterEqual(tight.start_frame, 0)
        self.assertLessEqual(tight.end_frame, total)

        # Zoom-out clamps to full range
        wide = studio.zoom_span(tight, total, factor=0.001, min_frames=min_f)
        self.assertEqual(wide, full)

        # Pan left/right clamps to [0, total]
        self.assertEqual(studio.pan_span(tight, total, -total * 2).start_frame, 0)
        self.assertEqual(studio.pan_span(tight, total, total * 2).end_frame, total)

        with self.assertRaises(ValueError):
            studio.zoom_span(full, total, factor=0.0)

    def test_zoom_to_selection_valid_narrow_and_empty(self) -> None:
        total = 48000 * 10
        full = SampleSpan(0, total)
        min_f = studio.min_view_frames(48000, total)  # 4800

        # Empty or None selection returns None (caller leaves view_span intact)
        self.assertIsNone(studio.zoom_to_selection(full, None, total, min_frames=min_f))
        self.assertIsNone(
            studio.zoom_to_selection(full, SampleSpan(1000, 1000), total, min_frames=min_f)
        )
        self.assertIsNone(studio.zoom_to_selection(SampleSpan(0, 0), SampleSpan(0, 100), 0))

        # Selection wider than min_frames zooms directly to selection bounds
        wide_sel = SampleSpan(48000 * 2, 48000 * 5)
        self.assertEqual(
            studio.zoom_to_selection(full, wide_sel, total, min_frames=min_f),
            wide_sel,
        )

        # Selection narrower than min_frames expands around selection center to min_frames
        narrow_sel = SampleSpan(100000, 100500)
        zoomed_narrow = studio.zoom_to_selection(full, narrow_sel, total, min_frames=min_f)
        self.assertIsNotNone(zoomed_narrow)
        self.assertEqual(zoomed_narrow.frames, min_f)
        self.assertLessEqual(zoomed_narrow.start_frame, narrow_sel.start_frame)
        self.assertGreaterEqual(zoomed_narrow.end_frame, narrow_sel.end_frame)

        # Narrow selection near start clamps cleanly to [0, min_frames]
        near_start = SampleSpan(10, 100)
        self.assertEqual(
            studio.zoom_to_selection(full, near_start, total, min_frames=min_f),
            SampleSpan(0, min_f),
        )

        # Narrow selection near end clamps cleanly to [total - min_frames, total]
        near_end = SampleSpan(total - 100, total - 10)
        self.assertEqual(
            studio.zoom_to_selection(full, near_end, total, min_frames=min_f),
            SampleSpan(total - min_f, total),
        )

    def test_center_span_on_frame_preserves_width_and_clamps(self) -> None:
        total = 48000 * 20
        view = SampleSpan(0, 48000 * 4)  # width = 192000

        # Middle click centers view around target while preserving width
        centered = studio.center_span_on_frame(view, total, 48000 * 10)
        self.assertEqual(centered.frames, view.frames)
        self.assertEqual(centered.start_frame, 48000 * 8)
        self.assertEqual(centered.end_frame, 48000 * 12)

        # Click near start clamps to 0 while preserving width
        at_start = studio.center_span_on_frame(view, total, 1000)
        self.assertEqual(at_start, SampleSpan(0, view.frames))

        # Click near end clamps to total while preserving width
        at_end = studio.center_span_on_frame(view, total, total - 500)
        self.assertEqual(at_end, SampleSpan(total - view.frames, total))

        # Out-of-bounds target clamps cleanly
        self.assertEqual(studio.center_span_on_frame(view, total, -5000), SampleSpan(0, view.frames))
        self.assertEqual(
            studio.center_span_on_frame(view, total, total + 5000),
            SampleSpan(total - view.frames, total),
        )

        # Full-view span remains unchanged
        full = SampleSpan(0, total)
        self.assertEqual(studio.center_span_on_frame(full, total, 48000 * 5), full)


if __name__ == "__main__":
    unittest.main()
