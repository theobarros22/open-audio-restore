"""Regression coverage for stereo model runners."""
from array import array
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import wave

from oar.backends.stems import STEMS_MODEL_MANIFESTS, StemsConfig, StemsModelAdapter


class StereoRunnerTests(unittest.TestCase):
    def test_joint_runner_receives_both_channels_once(self):
        root = Path("test-output/stems-stereo")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            source = Path(folder) / "source.wav"
            samples = array("h", [1000, -1000, 2000, -2000])
            with wave.open(str(source), "wb") as wav:
                wav.setparams((2, 2, 16000, 0, "NONE", ""))
                wav.writeframes(samples.tobytes())
            calls = []

            def runner(channels, rate, provider):
                calls.append((channels, rate, provider))
                return [[value * 0.5 for value in channel] for channel in channels], None

            manifest = replace(STEMS_MODEL_MANIFESTS["mdx-net-inst-hq3-onnx"], sample_rate_hz=16000)
            adapter = StemsModelAdapter(manifest, stereo_runner=runner)
            result = adapter.process(source, config=StemsConfig())
            self.assertEqual(len(calls), 1)
            channels, rate, _ = calls[0]
            self.assertEqual(rate, 16000)
            self.assertEqual(len(channels), 2)
            self.assertEqual(channels[0], [-sample for sample in channels[1]])
            self.assertEqual(result.channels, 2)

    def test_joint_runner_rejects_missing_output_channel(self):
        root = Path("test-output/stems-stereo")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            source = Path(folder) / "source.wav"
            with wave.open(str(source), "wb") as wav:
                wav.setparams((2, 2, 16000, 0, "NONE", ""))
                wav.writeframes(b"\0\0" * 8)
            manifest = replace(STEMS_MODEL_MANIFESTS["mdx-net-inst-hq3-onnx"], sample_rate_hz=16000)
            adapter = StemsModelAdapter(manifest, stereo_runner=lambda channels, rate, provider: ([channels[0]], None))
            with self.assertRaisesRegex(ValueError, "one channel per input"):
                adapter.process(source)

    def test_joint_runner_can_opt_in_to_other_sample_rates(self):
        root = Path("test-output/stems-stereo")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            source = Path(folder) / "source.wav"
            with wave.open(str(source), "wb") as wav:
                wav.setparams((2, 2, 48000, 0, "NONE", ""))
                wav.writeframes(b"\0\0" * 8)
            manifest = replace(STEMS_MODEL_MANIFESTS["mdx-net-inst-hq3-onnx"], sample_rate_hz=44100)
            calls = []
            def runner(channels, rate, provider):
                calls.append(rate)
                return channels, None
            adapter = StemsModelAdapter(manifest, stereo_runner=runner)
            with self.assertRaisesRegex(ValueError, "sample rate"):
                adapter.process(source)
            result = adapter.process(source, config=StemsConfig(allow_resample=True))
            self.assertEqual(calls, [48000])
            self.assertEqual(result.rate_hz, 48000)
            self.assertEqual(result.frames, 4)

    def test_resampling_budget_accounts_for_expanded_model_input(self):
        root = Path("test-output/stems-stereo")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            source = Path(folder) / "source.wav"
            with wave.open(str(source), "wb") as wav:
                wav.setparams((2, 2, 8000, 0, "NONE", ""))
                wav.writeframes(b"\0\0" * 8)
            manifest = replace(STEMS_MODEL_MANIFESTS["mdx-net-inst-hq3-onnx"], sample_rate_hz=44100)
            adapter = StemsModelAdapter(manifest, stereo_runner=lambda channels, rate, provider: (channels, None))
            config = StemsConfig(allow_resample=True, max_working_bytes=1024 * 1024 + 5000)
            with self.assertRaisesRegex(ValueError, "memory"):
                adapter.process(source, config=config)


if __name__ == "__main__":
    unittest.main()
