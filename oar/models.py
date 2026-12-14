"""Offline-first neural model manifest validation and artifact verification."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import importlib.util
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys
from typing import Any

DEFAULT_MODELS_DIR = Path.home() / ".open-audio-restore" / "models"
_HEX64 = frozenset("0123456789abcdef")
_VALID_TASKS = frozenset({"voice_denoise", "stems"})
_HASH_CHUNK_BYTES = 65536


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _validate_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    return value


def _validate_filename(value: Any) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("filename must be a non-empty single filename.")
    if "\x00" in value or "/" in value or "\\" in value or ".." in value:
        raise ValueError("filename must not contain path separators or '..'.")
    if value in (".", ".."):
        raise ValueError("filename must be a valid single filename.")
    posix_path = PurePosixPath(value)
    win_path = PureWindowsPath(value)
    if posix_path.name != value or win_path.name != value or win_path.drive:
        raise ValueError("filename must be a single filename without directory components.")
    return value


def _validate_sha256(value: Any) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or not all(ch in _HEX64 for ch in value)
    ):
        raise ValueError("sha256 must be a 64-character lowercase hexadecimal string.")
    return value


def _validate_shape(value: Any, name: str) -> tuple[int | str, ...]:
    if not isinstance(value, tuple) or len(value) == 0:
        raise ValueError(f"{name} must be a non-empty tuple of positive ints or strings.")
    for dim in value:
        if isinstance(dim, bool):
            raise ValueError(f"{name} dimensions must be positive ints or non-empty strings.")
        if isinstance(dim, int):
            if dim <= 0:
                raise ValueError(f"{name} integer dimensions must be positive.")
        elif isinstance(dim, str):
            if not dim.strip():
                raise ValueError(f"{name} string dimensions must be non-empty.")
        else:
            raise ValueError(f"{name} dimensions must be positive ints or non-empty strings.")
    return value


def _validate_providers(value: Any) -> tuple[str, ...]:
    if not isinstance(value, tuple) or len(value) == 0:
        raise ValueError("providers must be a non-empty tuple of provider names.")
    for item in value:
        _validate_non_empty_str(item, "providers entry")
    return value


def _parse_sequence_field(raw: Any, name: str) -> tuple[Any, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple.")
    return tuple(raw)


@dataclass(frozen=True)
class ModelManifest:
    """Strict provenance, license, shape, and integrity manifest for an ONNX model."""

    model_id: str
    version: str
    task: str
    provenance_url: str
    code_license: str
    weights_license: str
    filename: str
    sha256: str
    size_bytes: int
    sample_rate_hz: int
    input_shape: tuple[int | str, ...]
    output_shape: tuple[int | str, ...]
    stateful: bool
    delay_frames: int
    providers: tuple[str, ...] = ("CPUExecutionProvider",)

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.model_id, "model_id")
        _validate_non_empty_str(self.version, "version")
        if not isinstance(self.task, str) or self.task not in _VALID_TASKS:
            raise ValueError("task must be 'voice_denoise' or 'stems'.")
        _validate_non_empty_str(self.provenance_url, "provenance_url")
        _validate_non_empty_str(self.code_license, "code_license")
        _validate_non_empty_str(self.weights_license, "weights_license")
        _validate_filename(self.filename)
        _validate_sha256(self.sha256)
        size = _validate_int(self.size_bytes, "size_bytes")
        if size <= 0:
            raise ValueError("size_bytes must be a positive integer.")
        rate = _validate_int(self.sample_rate_hz, "sample_rate_hz")
        if rate <= 0:
            raise ValueError("sample_rate_hz must be a positive integer.")
        _validate_shape(self.input_shape, "input_shape")
        _validate_shape(self.output_shape, "output_shape")
        if not isinstance(self.stateful, bool):
            raise ValueError("stateful must be a boolean.")
        delay = _validate_int(self.delay_frames, "delay_frames")
        if delay < 0:
            raise ValueError("delay_frames must be a non-negative integer.")
        _validate_providers(self.providers)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the manifest to a JSON-compatible dictionary."""
        return {
            "model_id": self.model_id,
            "version": self.version,
            "task": self.task,
            "provenance_url": self.provenance_url,
            "code_license": self.code_license,
            "weights_license": self.weights_license,
            "filename": self.filename,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "sample_rate_hz": self.sample_rate_hz,
            "input_shape": list(self.input_shape),
            "output_shape": list(self.output_shape),
            "stateful": self.stateful,
            "delay_frames": self.delay_frames,
            "providers": list(self.providers),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelManifest:
        """Deserialize and strictly validate a ModelManifest from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("ModelManifest data must be a mapping.")

        required_fields = (
            "model_id",
            "version",
            "task",
            "provenance_url",
            "code_license",
            "weights_license",
            "filename",
            "sha256",
            "size_bytes",
            "sample_rate_hz",
            "input_shape",
            "output_shape",
            "stateful",
            "delay_frames",
        )
        for field_name in required_fields:
            if field_name not in data:
                raise ValueError(f"ModelManifest requires '{field_name}'.")

        providers_raw = data.get("providers", ("CPUExecutionProvider",))
        providers = _parse_sequence_field(providers_raw, "providers")

        return cls(
            model_id=data["model_id"],
            version=data["version"],
            task=data["task"],
            provenance_url=data["provenance_url"],
            code_license=data["code_license"],
            weights_license=data["weights_license"],
            filename=data["filename"],
            sha256=data["sha256"],
            size_bytes=data["size_bytes"],
            sample_rate_hz=data["sample_rate_hz"],
            input_shape=_parse_sequence_field(data["input_shape"], "input_shape"),
            output_shape=_parse_sequence_field(data["output_shape"], "output_shape"),
            stateful=data["stateful"],
            delay_frames=data["delay_frames"],
            providers=providers,
        )


def onnxruntime_available() -> bool:
    """Return True when the optional onnxruntime package is installed."""
    return importlib.util.find_spec("onnxruntime") is not None


def verify_model_artifact(
    manifest: ModelManifest,
    models_dir: Path | str | None = None,
) -> Path:
    """Verify an already-installed local model artifact against its manifest.

    Performs no network access or implicit downloads.
    """
    if not isinstance(manifest, ModelManifest):
        raise ValueError("manifest must be a ModelManifest.")

    base_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    artifact = base_dir / manifest.filename
    if not artifact.is_file():
        raise FileNotFoundError(f"Model artifact not installed: {artifact}")

    if artifact.stat().st_size != manifest.size_bytes:
        raise ValueError("Model artifact size mismatch.")

    digest = hashlib.sha256()
    with artifact.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)

    if digest.hexdigest() != manifest.sha256:
        raise ValueError("Model artifact SHA-256 mismatch.")

    return artifact.resolve()


def bundled_models_dir() -> Path | None:
    """Models shipped next to the frozen Windows executable, if any."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "models"
    return None


def model_search_dirs(models_dir: Path | str | None = None) -> tuple[Path, ...]:
    """Directories searched for model artifacts, in priority order.

    An explicit ``models_dir`` is the only place searched. Otherwise:
    ``OAR_MODELS_DIR``, the per-user ``~/.open-audio-restore/models`` and the
    folder bundled with the installed application.
    """
    if models_dir is not None:
        return (Path(models_dir),)
    dirs: list[Path] = []
    env = os.environ.get("OAR_MODELS_DIR")
    if env:
        dirs.append(Path(env))
    dirs.append(DEFAULT_MODELS_DIR)
    bundled = bundled_models_dir()
    if bundled is not None:
        dirs.append(bundled)
    return tuple(dirs)


def locate_model_artifact(
    manifest: ModelManifest,
    models_dir: Path | str | None = None,
) -> Path:
    """Find and verify the first installed copy of a model artifact.

    A copy that exists but fails size or SHA-256 verification raises instead of
    silently falling through to another directory. No network access.
    """
    dirs = model_search_dirs(models_dir)
    for directory in dirs:
        if (directory / manifest.filename).is_file():
            return verify_model_artifact(manifest, directory)
    searched = ", ".join(str(d) for d in dirs)
    raise FileNotFoundError(f"Model artifact {manifest.filename} not installed (searched: {searched}).")


def describe_model(
    manifest: ModelManifest,
    *,
    models_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Return a structured readiness summary for a model manifest."""
    if not isinstance(manifest, ModelManifest):
        raise ValueError("manifest must be a ModelManifest.")

    runtime_ok = onnxruntime_available()
    artifact_verified = False
    try:
        locate_model_artifact(manifest, models_dir=models_dir)
    except FileNotFoundError:
        status = "missing_weights"
    except ValueError:
        status = "corrupted_weights"
    else:
        artifact_verified = True
        status = "ready" if runtime_ok else "missing_runtime"

    return {
        "model_id": manifest.model_id,
        "version": manifest.version,
        "task": manifest.task,
        "code_license": manifest.code_license,
        "weights_license": manifest.weights_license,
        "sample_rate_hz": manifest.sample_rate_hz,
        "delay_frames": manifest.delay_frames,
        "runtime_available": runtime_ok,
        "artifact_verified": artifact_verified,
        "status": status,
        "classic_fallback_available": True,
    }
