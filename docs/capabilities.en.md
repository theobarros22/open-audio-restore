# open-audio-restore capabilities

[English](capabilities.en.md) · [Português](capabilities.pt-BR.md) · [简体中文](capabilities.zh-CN.md) · [Repository README](../README.md)

open-audio-restore is a local Windows tool for cleaning up recordings, inspecting audio by channel and recovering usable speech from noisy material. This page describes the current version, the planned capabilities and the areas still open for research.

## Available now

- Open 16-bit PCM WAV files in mono or stereo and generate a separate spectrogram for each channel.
- Use the Windows interface to select a noise-only interval on the spectrogram or enter its start and end times. Reduce steady background noise using a profile calculated per channel.
- Listen to the original and processed audio from the beginning of each file. Save a new WAV while preserving the original, sample rate, channel count and sample count.
- Export the left and right channels as separate mono WAV files through the command line, preserving every PCM sample.
- Use the CLI for spectrogram generation, channel splitting and profile-based noise reduction.

## Planned for the complete restoration workflow

### Inspect and edit recordings

- Navigate a zoomable, scrollable spectrogram per channel to locate hum, hiss, whistles, mouth clicks and other disturbances. Correlate a visible feature with its position in the recording.
- Select a region in time and frequency and adjust its gain with smooth edges. This can target a narrow hum or an isolated whistle while leaving other frequencies outside the selected region alone.
- Read long recordings in blocks and cache the visible spectrogram. Extend input support to validated PCM24, float32 WAV and FLAC formats.
- Route channels explicitly, including L/R split and swap, isolated monitoring and controlled downmix. A channel operation works with the channels already recorded.

### Clean up and recover speech

- Learn and reuse a noise profile with its sample rate, channel layout and analysis settings. Adjust the reduction strength to balance residual noise and speech clarity.
- Add optional local speech enhancement for changing backgrounds such as fans, room noise and traffic. Measure speech intelligibility, consonant preservation and processing artifacts before promoting a model.
- Compare the same passage before and after treatment with synchronized playback and optional level matching. Listen to the removed signal to hear whether breaths, syllables or other wanted sounds are being lost.
- Save a non-destructive project with selections and processing settings. Reopen the session, revise the result and export a separate WAV. Show progress and allow cancellation during long renders.

### Separate voice from music

- Estimate two aligned tracks from a mixed recording: vocal and accompaniment. Solo, mute and compare each result and export both as WAV files with matching duration.
- Measure how much accompaniment leaks into the vocal and how much vocal leaks into the accompaniment. This supports making backing tracks and recovering a more usable vocal from existing mixes.

## Applications

- **Podcasts, interviews and training:** reduce background noise and improve spoken-word intelligibility.
- **Film, video and documentaries:** clean dialogue recorded on location, inspect individual microphones stored in stereo channels and remove selected interference.
- **Archives and personal recordings:** recover intelligibility from noisy material while keeping the original for comparison.
- **Music and production:** inspect frequency problems, route channels and prepare vocal or accompaniment tracks.

## Research after the planned milestones

Reverberation reduction, clipping repair, overlapping-speaker separation, four or more music stems, DAW plugins and real-time system audio processing are research directions. Each requires a separate benchmark before release. Restoration can improve audio that survives in a recording. Where speech or signal detail was erased, clipped severely or never captured, any reconstruction is an estimate.

## How results will be validated

The project will use WAV fixtures and authorized recordings with known references, aligned listening comparisons and measurements of clarity, artifacts, source leakage, memory and render time. The first release targets local processing on Windows. The quality targets apply to the tested material, model versions and hardware.
