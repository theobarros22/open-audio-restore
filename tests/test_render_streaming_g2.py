"""Memory preflight rejects oversized renders before reading audio or writing output."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import wave

from oar.render import RenderRequest, render
from oar.spectral import StftConfig


class RenderMemoryBudgetTests(TestCase):
    def setUp(self):
        out = Path(__file__).resolve().parents[1] / 'test-output' / 'render-g2'
        out.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=out)
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name) / 'input.wav'
        with wave.open(str(self.source), 'wb') as w:
            w.setparams((1, 2, 8000, 0, 'NONE', ''))
            w.writeframes(b'\x00\x00' * 1024)

    def test_tiny_budget_rejected_before_audio_read_or_output(self):
        output = Path(self.directory.name) / 'output.wav'
        request = RenderRequest(source=self.source, output_paths={'treated': output},
                                max_working_bytes=1, config=StftConfig(fft_size=64, hop_size=16))
        with patch('oar.render.read_blocks', side_effect=AssertionError('audio read')):
            with self.assertRaisesRegex(ValueError, 'memory budget'):
                render(request)
        self.assertFalse(output.exists())

    def test_normal_budget_preserves_small_render(self):
        request = RenderRequest(source=self.source, config=StftConfig(fft_size=64, hop_size=16))
        result = render(request, return_samples=True)
        self.assertEqual(result.frames, 1024)
        self.assertEqual(len(result.treated_float[0]), 1024)

    def test_invalid_budget_is_rejected(self):
        for budget in (0, -1, True, 1.5):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                RenderRequest(source=self.source, max_working_bytes=budget)
