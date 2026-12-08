"""Project sources requiring explicit selection reach Studio relinking."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import studio


class ProjectRelinkTests(unittest.TestCase):
    def test_blocked_implicit_source_requests_explicit_relink(self):
        instance = studio.Studio.__new__(studio.Studio)
        instance._schedule = Mock()
        instance._on_project_missing = Mock()
        class ImmediateThread:
            def __init__(self, target, **kwargs):
                self.target = target
            def start(self):
                self.target()
        with patch.object(studio.threading, 'Thread', ImmediateThread), \
             patch.object(studio, 'load_project', return_value=Mock(operations=[])), \
             patch.object(studio, 'resolve_project_source', side_effect=studio.SourceSelectionRequired('select')):
            instance._resolve_project_async(Path('project.json'), (1, 2, 3, 4))
        instance._schedule.assert_called_once_with(instance._on_project_missing, Path('project.json'), (1, 2, 3, 4))
