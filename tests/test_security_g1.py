"""Security boundary regression tests for externally supplied project files."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from oar.project import Project, SourceSelectionRequired, _is_remote_drive, load_project, resolve_project_source


class ProjectSecurityTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / 'test-output' / 'g1-security'
        root.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'untrusted.oar.json'

    def test_oversized_project_rejected_before_parsing(self):
        self.path.write_bytes(b' ' * (16 * 1024 * 1024 + 1))
        with patch('oar.project.json.loads', side_effect=AssertionError('parsed oversized file')):
            with self.assertRaises(ValueError):
                load_project(self.path)

    def test_deep_project_rejected_as_validation_error(self):
        data = Project().to_dict()
        nested = 0
        for _ in range(40):
            nested = [nested]
        data['operations'] = [{'data': nested}]
        self.path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '(?i)depth|deep|nest'):
            load_project(self.path)

    def test_too_many_operations_rejected(self):
        data = Project().to_dict()
        data['operations'] = [{} for _ in range(1001)]
        self.path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '(?i)limit|many|operations'):
            load_project(self.path)

    def test_implicit_unc_source_rejected_before_filesystem_access(self):
        project = Project(source_path=r'\\server\share\input.wav')
        with patch.object(Path, 'is_file', side_effect=AssertionError('network accessed')):
            with self.assertRaisesRegex(SourceSelectionRequired, '(?i)network|remote|unc'):
                resolve_project_source(project)

    def test_implicit_device_source_rejected_before_filesystem_access(self):
        project = Project(source_path=r'\\.\PhysicalDrive0')
        with patch.object(Path, 'is_file', side_effect=AssertionError('device accessed')):
            with self.assertRaisesRegex(ValueError, '(?i)device|path|namespace'):
                resolve_project_source(project)

    def test_explicit_device_source_rejected_before_filesystem_access(self):
        with patch.object(Path, 'is_file', side_effect=AssertionError('device accessed')):
            with self.assertRaisesRegex(ValueError, '(?i)device|path|namespace'):
                resolve_project_source(Project(), r'\\.\PhysicalDrive0')

    def test_parser_recursion_is_a_controlled_error(self):
        self.path.write_text('{"x":' + '[' * 2000 + '0' + ']' * 2000 + '}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '(?i)depth|deep|nest'):
            load_project(self.path)

    def test_total_markers_and_regions_limited_before_construction(self):
        data = Project().to_dict()
        data['markers'] = [{}] * 5001
        data['regions'] = [{}] * 5000
        self.path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '(?i)too many|limit'):
            load_project(self.path)

    def test_implicit_mapped_drive_blocked_before_source_access(self):
        project = Project(source_path=r'Z:\audio\input.wav')
        with patch('oar.project._is_remote_drive', return_value=True, create=True), \
             patch.object(Path, 'is_file', side_effect=AssertionError('network accessed')):
            with self.assertRaisesRegex(SourceSelectionRequired, '(?i)network|remote'):
                resolve_project_source(project)

    @unittest.skipUnless(__import__('os').name == 'nt', 'Windows API')
    def test_remote_drive_uses_windows_drive_type(self):
        with patch('ctypes.windll.kernel32.GetDriveTypeW', return_value=4) as get_type:
            self.assertTrue(_is_remote_drive(Path(r'Z:\audio\input.wav')))
            get_type.assert_called_once_with('Z:\\')

    def test_implicit_junction_blocked_before_source_access(self):
        project = Project(source_path=str(self.path.parent / 'link' / 'input.wav'))
        with patch('os.path.isjunction', side_effect=lambda p: str(p).endswith('link')), \
             patch.object(Path, 'is_file', side_effect=AssertionError('link accessed')):
            with self.assertRaisesRegex(SourceSelectionRequired, '(?i)link|junction'):
                resolve_project_source(project)

    def test_explicit_url_and_dos_devices_rejected_before_filesystem(self):
        for name in ('https://example.invalid/audio.wav', 'NUL', r'C:\audio\CON.wav', 'COM¹.wav', 'LPT².txt'):
            with self.subTest(name=name), patch.object(Path, 'is_file', side_effect=AssertionError('accessed')):
                with self.assertRaises(ValueError):
                    resolve_project_source(Project(), name)

    def test_drive_relative_source_rejected_before_filesystem(self):
        with patch.object(Path, 'is_file', side_effect=AssertionError('accessed')):
            with self.assertRaises(ValueError):
                resolve_project_source(Project(source_path=r'Z:audio.wav'))


if __name__ == '__main__':
    unittest.main()
