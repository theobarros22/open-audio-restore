# open-audio-restore capabilities

[English](capabilities.en.md) · [Português](capabilities.pt-BR.md) · [简体中文](capabilities.zh-CN.md) · [English README](../README.en.md)

open-audio-restore is a local Windows project for inspecting and restoring audio. This page distinguishes available functionality from planned work.

## Available now

- Read, edit and export mono/stereo PCM16, PCM24 and PCM32 WAV at the source bit depth in bounded blocks; split stereo to mono L/R without changing samples.
- Open float WAV, FLAC, MP3, M4A/AAC, Ogg/Opus and AIFF (with FFmpeg) through a cached 24-bit PCM working copy; the original is never modified.
- Navigate channel-specific spectrograms and waveform overviews with zoom, pan, a frame-based selection and a shared navigation cursor.
- Learn per-channel noise profiles; apply noise reduction and time-frequency gain masks with smooth edges.
- Compare a selected passage before/after and listen to the aligned residual (`original − treated`). Export to a new WAV, preserving the original.
- Save and reopen `.oar.json` projects with selections, markers and regions; undo/redo edits during the current session. Cancel renders and reject stale results.
- Use CLI commands for splitting, spectrogram generation and profile-based noise reduction.

## Planned or under evaluation

- Streaming the entire DSP and model pipeline with bounded memory; 32-bit float export and AI voice enhancement above 16-bit.
- Local speech enhancement with verified model artifacts, licenses, real inference and listening evaluation. Example manifests currently have placeholder hashes.
- Two aligned vocal/accompaniment stems, isolated listening and leakage evaluation. A simulated adapter is not evidence of a validated model or usable separation.
- Clipping repair, reverberation reduction, overlapping-speaker separation, four stems, DAW plugins and real-time audio, each subject to separate research and validation.

## Applications and limits

The classic tools support inspection and cautious cleanup of interviews, podcasts, documentaries and archives. They cannot automatically synchronize independent recorders or recover separate voices from an already mixed track. Spectral noise reduction does not guarantee removal of echo, comb filtering or clipping. Restoration can only estimate details that were lost or never captured.

## Validation

Tests use synthetic fixtures and authorized recordings. Results should report channel integrity, alignment, audible artifacts, processing time and memory. The [integration report](continuation-validation.md) documents measured workloads and their limits; individual benchmarks do not guarantee all Studio interactions.
