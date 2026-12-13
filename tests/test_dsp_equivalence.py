"""The numpy DSP must reproduce the original pure-Python algorithms sample for sample."""
from __future__ import annotations

from array import array
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from oar.profile import fft_complex, hann_window, learn_profile
from oar.render import ProfileDenoiseOp, RenderRequest, SpectralGainOp, _smooth_box_weight, render
from oar.spectral import StftConfig, analyze_tile, rfft_magnitudes
from oar.timeline import FrequencyBand, SampleSpan

RATE = 8000
SIZE, HOP = 256, 64


def _reference_channel(samples, ops, size, hop, rate):
    """Original per-frame pure-Python STFT loop (render.py before numpy), one channel."""
    n = len(samples)
    window = hann_window(size)
    output = [0.0] * n
    norm = [0.0] * n
    previous = {}
    freqs = [min(k, size - k) * rate / size for k in range(size)]
    first = ((0 + hop - size) // hop) * hop
    for off in range(first, n, hop):
        low, high = max(0, -off), min(size, n - off)
        frame = [0.0] * size
        for i in range(low, high):
            frame[i] = samples[off + i] * window[i]
        bins = fft_complex(frame, size)
        gains = [1.0] * size
        for idx, op in enumerate(ops):
            if op[0] == "denoise":
                _, power, minimum = op
                values = [max(minimum, math.sqrt(max(0.0, 1.0 - 2.1 * p / max(1e-12, abs(v) ** 2))))
                          for v, p in zip(bins, power)]
                values = [0.025 * values[k - 1] + 0.95 * g + 0.025 * values[(k + 1) % size]
                          for k, g in enumerate(values)]
                old = previous.get(idx)
                if old is not None:
                    values = [v if v >= o else 0.88 * v + 0.12 * o for v, o in zip(values, old)]
                previous[idx] = values
                gains = [g * v for g, v in zip(gains, values)]
            else:
                _, gain_op = op
                wt = _smooth_box_weight(off + size / 2.0, float(gain_op.span.start_frame),
                                        float(gain_op.span.end_frame), float(gain_op.fade_frames))
                if wt > 0:
                    for k, f in enumerate(freqs):
                        wf = _smooth_box_weight(f, gain_op.band.low_hz, gain_op.band.high_hz, gain_op.fade_hz)
                        if wf > 0:
                            gains[k] *= 10.0 ** (gain_op.gain_db * wt / 20.0 * wf)
        inv = fft_complex([v.conjugate() * g for v, g in zip(bins, gains)], size)
        for i in range(low, high):
            output[off + i] += inv[i].real * window[i] / size
            norm[off + i] += window[i] ** 2
    return [output[j] / norm[j] if norm[j] > 1e-12 else float(samples[j]) for j in range(n)]


class DspEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        rng = random.Random(7)
        self.frames = 3000
        self.channels = [
            [round(6000 * math.sin(2 * math.pi * 440 * i / RATE) + rng.gauss(0, 900)) for i in range(self.frames)],
            [round(4000 * math.sin(2 * math.pi * 1300 * i / RATE) + rng.gauss(0, 1500)) for i in range(self.frames)],
        ]
        self.source = self.root / "src.wav"
        interleaved = array("h", (v for pair in zip(*self.channels) for v in pair))
        with wave.open(str(self.source), "wb") as wav:
            wav.setparams((2, 2, RATE, 0, "NONE", ""))
            wav.writeframes(interleaved.tobytes())

    def _render(self, name, ops, profiles, budget, span=None):
        paths = {"treated": self.root / f"{name}-t.wav", "residual": self.root / f"{name}-r.wav"}
        render(RenderRequest(source=self.source, operations=ops, outputs=("treated", "residual"),
                             output_paths=paths, profiles=profiles, span=span,
                             config=StftConfig(fft_size=SIZE, hop_size=HOP), max_working_bytes=budget,
                             block_frames=512))
        out = {}
        for key, path in paths.items():
            with wave.open(str(path), "rb") as wav:
                data = array("h")
                data.frombytes(wav.readframes(wav.getnframes()))
            out[key] = (list(data[0::2]), list(data[1::2]))
        return out

    def test_denoise_and_band_gain_match_reference_in_memory_and_streaming(self):
        cfg = StftConfig(fft_size=SIZE, hop_size=HOP)
        profile = learn_profile(self.source, SampleSpan(0, 1200), config=cfg, profile_id="p")
        gain = SpectralGainOp(span=SampleSpan(800, 2200), band=FrequencyBand(300.0, 1500.0), gain_db=-9.0,
                              channels=(1,), fade_frames=200, fade_hz=120.0)
        ops = (ProfileDenoiseOp(profile_id="p", limit_db=15.0), gain)
        expected = []
        for ch in (0, 1):
            ref_ops = [("denoise", profile.power_bins[ch], 10.0 ** (-15.0 / 20.0))]
            if ch == 1:
                ref_ops.append(("gain", gain))
            treated = _reference_channel(self.channels[ch], ref_ops, SIZE, HOP, RATE)
            expected.append([max(-32768, min(32767, round(v))) for v in treated])
        span = SampleSpan(321, 2777)
        for name, budget in (("memory", 512 * 1024 * 1024), ("streaming", 1024 * 1024 + 400_000)):
            with self.subTest(path=name):
                module = sys.modules["oar.render"]
                with patch.object(module, "_stream_dsp", wraps=module._stream_dsp) as streamed:
                    got = self._render(name, ops, {"p": profile}, budget, span=span)
                self.assertEqual(streamed.called, name == "streaming")
                for ch in (0, 1):
                    want = expected[ch][span.start_frame:span.end_frame]
                    diffs = [abs(a - b) for a, b in zip(got["treated"][ch], want)]
                    self.assertEqual(len(diffs), span.frames)
                    # Identical except for rare ties at exactly x.5 after float rounding.
                    self.assertLessEqual(max(diffs), 1)
                    self.assertLessEqual(sum(diffs), span.frames // 1000)

    def test_spectrogram_tile_matches_reference(self):
        cfg = StftConfig(fft_size=SIZE, hop_size=HOP)
        tile = analyze_tile(self.source, 1, SampleSpan(0, self.frames), cfg)
        bins = SIZE // 2 + 1
        for col in (0, 5, tile.columns - 1):
            start = tile.start_frame + col * HOP
            mags = rfft_magnitudes(self.channels[1][start:start + SIZE], SIZE)
            ref = []
            for mag in mags:
                db = 20.0 * math.log10(max(mag, 1e-12))
                ref.append(0 if db <= -cfg.drange_db else 255 if db >= 0
                           else min(255, max(0, round((db + cfg.drange_db) * 255.0 / cfg.drange_db))))
            got = list(tile.db_u8[col * bins:(col + 1) * bins])
            self.assertLessEqual(max(abs(a - b) for a, b in zip(got, ref)), 1)
            self.assertLessEqual(sum(a != b for a, b in zip(got, ref)), 2)


if __name__ == "__main__":
    unittest.main()
