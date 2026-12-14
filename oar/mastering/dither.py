"""TPDF dither applied only when an export reduces bit depth.

Rule (same idea as storytold/soundcraft's conversion path, MIT/Apache-2.0;
independent implementation): requantizing to fewer bits without dither turns
low-level detail (reverb tails, fades, room tone) into correlated distortion.
Triangular-PDF dither of +-1 LSB of the *target* format decorrelates that
error into a constant, signal-independent noise floor (about -101 dBFS RMS for
16-bit). Three guarantees:

* no dither when the output keeps or increases the depth (bit-exact paths
  stay bit-exact);
* digital silence stays digital silence: frames where every channel is
  zero (below SILENCE_EPSILON, to absorb STFT float residue) get no noise, so leading/trailing silence and gaps still read
  as true zeros;
* deterministic: a fixed seed per output gives the same bytes on every run
  and for every block size.

Samples are in the engine unit (float64, 16-bit LSB = 1.0).
"""
from __future__ import annotations

import zlib

import numpy as np

DITHER_MODES = ("auto", "off")
# STFT round trips leave ~1e-12 residue where the source was exactly zero; any
# magnitude below 2**-20 of a 16-bit LSB (about -217 dBFS, far below even a
# 32-bit LSB) is treated as digital silence.
SILENCE_EPSILON = 2.0 ** -20


def lsb_in_engine_units(sample_width: int) -> float:
    """Size of one least-significant bit of `sample_width`-byte PCM in 16-bit units."""
    if sample_width not in (2, 3, 4):
        raise ValueError("sample_width must be 2, 3 or 4 bytes.")
    return float(2.0 ** (16 - 8 * sample_width))


class TpdfDither:
    """Stateful TPDF dither generator for one output stream."""

    def __init__(self, out_width: int, *, seed: int = 0) -> None:
        self.out_width = out_width
        self.lsb = lsb_in_engine_units(out_width)
        self._rng = np.random.default_rng(seed)

    def apply(self, values: np.ndarray) -> np.ndarray:
        """Return `values` + TPDF noise (+-1 LSB peak), muted on digitally silent frames."""
        data = np.asarray(values, dtype=np.float64)
        frames = data.reshape(data.shape[0], -1)
        # Draw for every frame (silent ones included) so the noise sequence is
        # independent of where block boundaries or silences fall.
        pairs = self._rng.random((*frames.shape, 2))  # one draw stream, frame-major
        noise = (pairs[..., 0] - pairs[..., 1]) * self.lsb
        silent = np.all(np.abs(frames) < SILENCE_EPSILON, axis=1)
        noise[silent] = 0.0
        return (frames + noise).reshape(data.shape)


def make_dither(mode: str, source_width: int, out_width: int, *, stream: str = "treated") -> TpdfDither | None:
    """Return a TPDF ditherer when `mode` is "auto" and the export loses bits, else None."""
    if mode not in DITHER_MODES:
        raise ValueError(f"dither must be one of {DITHER_MODES}.")
    if mode == "off" or out_width >= source_width:
        return None
    return TpdfDither(out_width, seed=zlib.crc32(f"oar-tpdf:{stream}".encode()))
