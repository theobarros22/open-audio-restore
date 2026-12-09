"""Local, checksum-verified DeepFilterNet3 inference for voice processing."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path


_ASSET_HASHES = {
    "config.ini": "415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290",
    "checkpoints/model_120.ckpt.best": "23b92884f63ccf54bb026014604625ab231657b6480df65db4095c4c171e6003",
}


class DeepFilterRunner:
    """Run the verified DeepFilterNet3 assets on mono audio at 48 kHz."""

    def __init__(self, model_dir: Path | str) -> None:
        self.model_dir = Path(model_dir)
        self._verify_assets()

    def _verify_assets(self) -> None:
        for name, expected in _ASSET_HASHES.items():
            with (self.model_dir / name).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected:
                raise ValueError(f"DeepFilterNet asset checksum mismatch: {name}")
        checkpoints = list((self.model_dir / "checkpoints").glob("*.ckpt*"))
        if checkpoints != [self.model_dir / "checkpoints/model_120.ckpt.best"]:
            raise ValueError("DeepFilterNet model directory contains unexpected checkpoints.")

    def __call__(self, samples: list[float], rate: int, provider: str) -> list[float]:
        if rate != 48000:
            raise ValueError("DeepFilterNet requires 48000 Hz input.")
        if provider != "CPUExecutionProvider":
            raise ValueError("This DeepFilterNet runner supports CPUExecutionProvider.")
        if not samples or any(not math.isfinite(value) for value in samples):
            raise ValueError("DeepFilterNet requires non-empty, finite audio.")

        import torch
        from df.enhance import enhance, init_df

        if torch.cuda.is_available():
            raise RuntimeError("DeepFilterNet CPU execution requires a CPU-only PyTorch environment.")
        self._verify_assets()
        model, state, _ = init_df(str(self.model_dir.resolve()), log_level="ERROR", log_file=None)
        if state.sr() != rate:
            raise ValueError("DeepFilterNet model sample rate differs from the request.")
        audio = torch.tensor([samples], dtype=torch.float32)
        with torch.inference_mode():
            output = enhance(model, state, audio, pad=True)
        if tuple(output.shape) != (1, len(samples)) or not torch.isfinite(output).all():
            raise ValueError("DeepFilterNet returned invalid audio.")
        return output[0].tolist()
