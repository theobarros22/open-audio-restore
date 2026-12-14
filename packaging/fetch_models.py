"""Download pinned model artifacts for packaging or development, verifying SHA-256.

The application itself never downloads anything. This build-time helper fetches
the exact artifact named by a manifest (URL pinned to an upstream commit),
checks size and SHA-256 and only then moves it into place.

    python packaging/fetch_models.py [--dest DIR] [--model deepfilternet3-cpu]
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oar.backends.voice import VOICE_MODEL_MANIFESTS  # noqa: E402
from oar.models import DEFAULT_MODELS_DIR, verify_model_artifact  # noqa: E402

FETCHABLE = ("deepfilternet3-cpu",)


def fetch(model_id: str, dest: Path) -> Path:
    manifest = VOICE_MODEL_MANIFESTS[model_id]
    target = dest / manifest.filename
    if target.is_file():
        return verify_model_artifact(manifest, dest)
    dest.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(dir=dest, prefix=".fetch-", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(manifest.provenance_url, timeout=60) as response:
                while chunk := response.read(1 << 16):
                    size += len(chunk)
                    if size > manifest.size_bytes:
                        raise ValueError("Download is larger than the manifest size.")
                    digest.update(chunk)
                    tmp.write(chunk)
        except BaseException:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise
    if size != manifest.size_bytes or digest.hexdigest() != manifest.sha256:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"{model_id}: downloaded file does not match the pinned SHA-256.")
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, target)
    return verify_model_artifact(manifest, dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--model", choices=FETCHABLE, action="append")
    args = parser.parse_args()
    for model_id in args.model or FETCHABLE:
        path = fetch(model_id, args.dest)
        print(f"{model_id}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
