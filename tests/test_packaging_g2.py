"""Packaging regression: declared entrypoints must be present in the wheel."""
from pathlib import Path
import importlib.util
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parents[1]


class StudioWorkspaceTests(unittest.TestCase):
    def test_studio_does_not_write_workspace_in_install_directory(self):
        import studio
        temporary = MagicMock()
        temporary.__enter__.return_value = 'workspace'
        window = MagicMock()
        with patch.object(studio.tempfile, 'TemporaryDirectory', return_value=temporary) as make_temp, \
             patch.object(studio.tk, 'Tk', return_value=window), \
             patch.object(studio, 'Studio'):
            studio.main()
        self.assertNotIn('dir', make_temp.call_args.kwargs)
        temporary.__exit__.assert_called_once()


@unittest.skipUnless(importlib.util.find_spec('setuptools'), 'setuptools required for offline wheel build')
class PackagingTests(unittest.TestCase):
    def test_wheel_contains_cli_and_studio_entrypoint_modules(self):
        out = ROOT / 'test-output' / 'packaging-g2'
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            for name in ('pyproject.toml', 'README.md', 'LICENSE', 'audio.py', 'studio.py'):
                shutil.copy2(ROOT / name, source / name)
            for name in ('oar', 'benchmarks'):
                shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns('__pycache__'))
            subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--no-index',
                            '--no-build-isolation', '--wheel-dir', str(root), str(source)],
                           check=True, capture_output=True, text=True)
            wheel_path = next(root.glob('*.whl'))
            with zipfile.ZipFile(wheel_path) as wheel:
                files = set(wheel.namelist())
                self.assertTrue({'audio.py', 'studio.py'} <= files, files)
            env = root / 'venv'
            # --system-site-packages exposes the already-installed numpy dependency offline.
            subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(env)], check=True, capture_output=True)
            scripts = env / ('Scripts' if sys.platform == 'win32' else 'bin')
            python = scripts / ('python.exe' if sys.platform == 'win32' else 'python')
            cli = scripts / ('oar-cli.exe' if sys.platform == 'win32' else 'oar-cli')
            subprocess.run([str(python), '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel_path)],
                           check=True, cwd=root, capture_output=True)
            subprocess.run([str(cli), '--help'], check=True, cwd=root, capture_output=True)
            subprocess.run([str(python), '-c', 'import audio, studio; assert callable(studio.main)'],
                           check=True, cwd=root, capture_output=True)

            # Exercise the actual installed launcher with a real, hidden Tk window.
            # sitecustomize closes only this test process after the event loop starts.
            marker = root / 'studio-started.txt'
            hook = root / 'hook'
            hook.mkdir()
            (hook / 'sitecustomize.py').write_text(
                'import tkinter as tk\nfrom pathlib import Path\n'
                '_tk = tk.Tk\n'
                'def test_window(*args, **kwargs):\n'
                '    root = _tk(*args, **kwargs)\n'
                '    root.withdraw()\n'
                f'    root.after(500, lambda: (Path({str(marker)!r}).write_text("started"), root.destroy()))\n'
                '    return root\n'
                'tk.Tk = test_window\n', encoding='utf-8')
            launcher = scripts / ('oar-studio.exe' if sys.platform == 'win32' else 'oar-studio')
            environment = os.environ.copy()
            environment['PYTHONPATH'] = str(hook)
            launch = subprocess.run([str(launcher)], cwd=root, env=environment,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(launch.returncode, 0, launch.stdout + launch.stderr)
            self.assertEqual(marker.read_text(encoding='utf-8'), 'started')

            audio_file = root / 'user-audio.wav'
            with wave.open(str(audio_file), 'wb') as wav:
                wav.setparams((1, 2, 8000, 0, 'NONE', ''))
                wav.writeframes(b'\x01\x00' * 256)
            digest = hashlib.sha256(audio_file.read_bytes()).hexdigest()
            subprocess.run([str(python), '-m', 'pip', 'uninstall', '-y', 'open-audio-restore'],
                           check=True, cwd=root, capture_output=True, timeout=60)
            self.assertEqual(hashlib.sha256(audio_file.read_bytes()).hexdigest(), digest)


if __name__ == '__main__':
    unittest.main()
