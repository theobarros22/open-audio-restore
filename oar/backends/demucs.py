"""Local, checksum-verified Demucs inference for the stems adapter."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path


_HTDEMUCS_SHA256 = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"


class DemucsRunner:
    """Run the official htdemucs checkpoint on one or two channels at 44.1 kHz."""

    def __init__(self, model_path: Path | str) -> None:
        self.model_path = Path(model_path)
        with self.model_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != _HTDEMUCS_SHA256:
            raise ValueError("Demucs model checksum does not match the official checkpoint.")
        self._model = None

    def __call__(self, channels: list[list[float]], rate: int, provider: str):
        if rate != 44100:
            raise ValueError("Demucs requires 44100 Hz input.")
        if provider != "CPUExecutionProvider":
            raise ValueError("This Demucs runner supports CPUExecutionProvider.")
        if len(channels) not in (1, 2) or not channels[0]:
            raise ValueError("Demucs requires one or two non-empty channels.")
        if any(len(channel) != len(channels[0]) for channel in channels):
            raise ValueError("Demucs channels must have the same number of frames.")
        if any(not math.isfinite(value) for channel in channels for value in channel):
            raise ValueError("Demucs input must contain finite samples.")

        import torch
        from demucs.apply import apply_model
        from demucs.states import load_model

        if self._model is None:
            # Verify again immediately before loading the pickle-based checkpoint.
            with self.model_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != _HTDEMUCS_SHA256:
                raise ValueError("Demucs model checksum changed before loading.")
            self._model = load_model(self.model_path).cpu().eval()
        wave = torch.tensor(channels, dtype=torch.float32)
        if len(channels) == 1:
            wave = wave.repeat(2, 1)
        reference = wave.mean(0)
        mean = reference.mean()
        deviation = reference.std(unbiased=False)
        if deviation.item() < 1e-8:
            mean = torch.tensor(0.0)
            deviation = wave.square().mean().sqrt()
            if deviation.item() < 1e-8:
                return [[0.0] * len(channels[0]) for _ in channels], None
        with torch.inference_mode():
            outputs = apply_model(
                self._model, ((wave - mean) / deviation)[None],
                device="cpu", shifts=0, split=True, progress=False,
            )[0]
        vocal = outputs[self._model.sources.index("vocals")] * deviation + mean
        return [channel.tolist() for channel in vocal[:len(channels)]], None
