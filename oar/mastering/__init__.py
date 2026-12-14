"""Mastering tools: loudness/true-peak metering, dither, de-esser and limiter.

Every tool here works on float64 samples in *full-scale units* (1.0 = 0 dBFS),
shape (frames, channels). Helpers convert from the engine's 16-bit-LSB unit.
"""

FULL_SCALE_16 = 32768.0


def from_engine_units(samples):
    """Engine float64 in 16-bit LSB units -> full-scale float (1.0 = 0 dBFS)."""
    return samples / FULL_SCALE_16


def to_engine_units(samples):
    """Full-scale float -> engine float64 in 16-bit LSB units."""
    return samples * FULL_SCALE_16
