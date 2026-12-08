"""Headless integration regressions for selection and revision ownership."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import threading
import studio
from oar.history import EditHistory
from oar.project import Project
from oar.timeline import Region, SampleSpan


class StudioContinuationTests(unittest.TestCase):
    def bare(self):
        s = studio.Studio.__new__(studio.Studio)
        s.info = SimpleNamespace(frames=1000, rate_hz=1000, channels=2)
        s.source = Path('source.wav')
        s.fingerprint = object()
        s.selection_span = SampleSpan(100, 200)
        s.selection_channels = (1,)
        s.render_job_active = False
        s.history = EditHistory(Project())
        s._check_source_changed = Mock(return_value=False)
        s._start_region_render_job = Mock()
        s.status = Mock()
        return s

    def test_ab_uses_identical_selection_and_channels(self):
        s = self.bare()
        for output in ('original', 'treated', 'residual'):
            s.play_selection(output)
            kwargs = s._start_region_render_job.call_args.kwargs
            self.assertEqual(kwargs['region'].span, SampleSpan(100, 200))
            self.assertEqual(kwargs['region'].channels, (1,))
            self.assertEqual(kwargs['output'], output)

    def test_region_selection_restores_channels(self):
        s = self.bare()
        s._selected_region = Mock(return_value=Region('r', 200, 400, channels=(0,)))
        s._set_entries = Mock()
        s.refresh_selection = Mock()
        s.select_region()
        self.assertEqual(s.selection_span, SampleSpan(200, 400))
        self.assertEqual(s.selection_channels, (0,))

    def test_metadata_edit_invalidates_previous_render(self):
        s = self.bare()
        s.cleaned = Path('old-treated.wav')
        s.residual = Path('old-residual.wav')
        s.stop_playback = Mock()
        s._invalidate_render_result()
        self.assertIsNone(s.cleaned)
        self.assertIsNone(s.residual)
        s.stop_playback.assert_called_once()

    def test_stale_selection_does_not_start_delayed_playback(self):
        s = self.bare()
        s._closed = False
        s._job_seq = 3
        s._source_version = 2
        s._cancel_event = threading.Event()
        s._finish_render_job = Mock()
        s.play = Mock()
        s._on_region_render_success(3, 1, 2, None, Path('region.wav'),
            Region('r', 100, 200, channels=(1,)), False, object(),
            (SampleSpan(300, 400), (1,)))
        s.play.assert_not_called()
        s._finish_render_job.assert_called_once()

    def test_marker_edit_is_undoable_and_navigation_is_not(self):
        s = self.bare()
        s.markers = []
        s.cursor_frame = 123
        s._refresh_markers_ui = Mock()
        s._invalidate_render_result = Mock()
        s.refresh_buttons = Mock()
        s.create_marker()
        self.assertEqual(s.markers[0].frame, 123)
        self.assertEqual(s.history.undo_count, 1)
        marker = s.markers[0]
        s._selected_marker = Mock(return_value=marker)
        s.view_span = SampleSpan(0, 500)
        s._apply_view_span = Mock()
        s.jump_marker()
        self.assertEqual(s.history.undo_count, 1)
        s.delete_marker()
        self.assertEqual(s.markers, [])
        self.assertEqual(s.history.undo().project.markers, (marker,))

    def test_region_preview_and_export_share_render_channel_and_frame_contract(self):
        s = self.bare()
        del s._start_region_render_job
        s._source_version = 2
        s._job_seq = 0
        s._closed = False
        s.fingerprint = studio.SourceFingerprint('source.wav', 44, 1)
        s.stft_config = studio.StftConfig()
        s.operations = []
        s.profiles = {}
        s.workspace = str(Path('test-output').resolve())
        s.stop_playback = Mock()
        s.refresh_buttons = Mock()
        s._schedule = Mock()
        region = Region('right', 17, 89, channels=(1,))
        class ImmediateThread:
            def __init__(self, target, **kwargs):
                self.target = target
            def start(self):
                self.target()
        with patch.object(studio.threading, 'Thread', ImmediateThread), patch.object(studio, 'render', return_value=object()) as render:
            s._start_region_render_job(region=region, destination=Path('test-output/export-contract.wav'))
            export_request = render.call_args.args[0]
            s._start_region_render_job(region=region, destination=Path('test-output/preview-contract.wav'), output='original')
            preview_request = render.call_args.args[0]
        self.assertEqual(export_request.span, preview_request.span)
        self.assertEqual(export_request.channels, (1,))
        self.assertEqual(preview_request.channels, (1,))
        self.assertEqual(preview_request.operations, ())

    def test_old_source_hash_cannot_replace_current_hash(self):
        s = self.bare()
        s._source_version = 2
        s._closed = False
        s.source_sha256 = 'new'
        s._apply_source_hash(1, s.fingerprint, 'old')
        self.assertEqual(s.source_sha256, 'new')

    def test_project_open_result_rejects_source_or_revision_changes(self):
        s = self.bare()
        s._closed = False
        s._project_open_seq = 7
        s._source_version = 2
        s._job_seq = 3
        token = (7, 2, 1, 3)
        self.assertTrue(s._project_open_current(token))
        s._source_version += 1
        self.assertFalse(s._project_open_current(token))
        s._source_version = 2
        s.history.commit(Project(), 'edit')
        self.assertFalse(s._project_open_current(token))


if __name__ == '__main__':
    unittest.main()
