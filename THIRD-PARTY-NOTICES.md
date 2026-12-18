# Third-Party Notices

`open-audio-restore` is licensed under the MIT License (see [LICENSE](LICENSE)).

The core engine (`oar/`, `audio.py`, `studio.py`, `benchmarks/`) uses only the **Python Standard Library** and does not vendor third-party binaries or model weights in this repository.

## Optional External Tools & Runtimes

1. **FFmpeg** (external CLI invoked via `argv` without shell for `audio.py spectrum` and optional format conversion)
   - License: LGPL v2.1+ or GPL v2+/v3+ depending on the specific user-installed build.
   - Redistribution guidance: https://ffmpeg.org/legal.html
   - Note: `open-audio-restore` does not bundle FFmpeg binaries in source distributions. Any future portable Windows release that embeds FFmpeg must identify the exact build, license tier, and corresponding source offer.

2. **ONNX Runtime** (optional local CPU inference backend for P3/P5)
   - License: MIT License
   - Project: https://github.com/microsoft/onnxruntime

3. **Optional Opt-In Model Weights (P3 / P5)**
   - Model artifacts (such as DeepFilterNet, DPDFNet2, MDX-Net, or BS-RoFormer) are **never downloaded implicitly** and are **not distributed inside this repository**.
   - Model manifests are experimental placeholders: their apparent licenses, byte sizes, and SHA-256 values must not be treated as verified artifact metadata. Before enabling any model, independently verify the official artifact, license, exact size, and digest.
