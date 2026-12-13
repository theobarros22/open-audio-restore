# open-audio-restore

![Conceptual illustration of open-audio-restore and its audio tools](docs/assets/open-audio-restore.webp)

[Download the Windows x64 Studio installer](https://github.com/theobarros22/open-audio-restore/releases/download/v0.2.0-beta.2/OpenAudioRestore-0.2.0-beta.2-windows-x64-setup.exe) · [Installation and build guide](docs/windows-installation.md#install-on-windows)

*The interface and code in this illustration are conceptual; “zero latency” is not a product guarantee.*

[English](README.en.md) · [Português](README.md) · [简体中文](README.zh-CN.md) · [Capabilities](docs/capabilities.en.md) · [Contributing](CONTRIBUTING.md)

See also [Multicamera recording with Hollyland microphones](docs/recording-multicamera-hollyland.en.md).

open-audio-restore is a free, open-source, non-destructive Windows audio restoration project. Its goal is to make speech clearer, inspect and edit spectral regions, and eventually help rebalance vocal and instrumental material. Processing runs locally and preserves the original recording.

## Download and explore Studio

[See the tools in Portuguese, English and Chinese](docs/ferramentas-studio-trilingue.md#english) · [Open Capture visual comparison](docs/open-capture.md)

[**Download Windows x64 installer — 0.2.0 beta 2**](https://github.com/theobarros22/open-audio-restore/releases/download/v0.2.0-beta.2/OpenAudioRestore-0.2.0-beta.2-windows-x64-setup.exe) · [Release notes and SHA-256](https://github.com/theobarros22/open-audio-restore/releases/tag/v0.2.0-beta.2)

Run the installer and open **Open Audio Restore** from the Start menu. Python is included. This unsigned beta was tested on the development host and a GitHub-hosted Windows Server 2022 virtual machine. [Installation guide](docs/windows-installation.md#install-on-windows).

![Installed Studio with overview, spectrogram and processing panel](docs/assets/studio-current-en.png)

The installed Studio shows a synthetic audio spectrogram, noise reduction and spectral mask controls. **Export MP4** is next to the language selector.

[View the MP4 export result](docs/assets/studio-mp4-export.png).

*The installed Studio with a synthetic stereo WAV. The overview sits above the spectrogram and the processing panel is on the right.*

- **Overview, spectrogram and waveform** let you inspect the audio and navigate with zoom and pan.
- **Selection and processing** provide profile noise reduction and spectral masking for a selected range.
- **Regions, markers and listening controls** organize portions of a project and let you compare the original, processed audio and residual.
- **Projects and history** support saving, reopening, undo, redo and exporting a new WAV.
- **Language** switches the interface between Portuguese, English and Simplified Chinese.

[Portuguese screenshot](docs/assets/studio-current-pt-BR.png) · [Simplified Chinese screenshot](docs/assets/studio-current-zh-CN.png)

## What we are building

Real recordings can contain background noise, narrow hums, clipped voice, faint instruments or channels that require separate treatment. The project aims to make each processing step audible, measurable and comparable, including listening to the removed residual.

Priorities:

1. **Restore dialogue and speech:** per-channel noise profiles, smooth time-frequency editing, residual listening, strength controls and optional local AI subject to validation.
2. **Balance voice and music:** investigate aligned vocal/accompaniment stems, clipping repair and remixing. These capabilities require separate models and listening tests.
3. **Integrity and privacy:** local processing, no implicit downloads, non-destructive projects and output without overwriting the source.

## Available today

- **PCM16/24/32 WAV block reading and bit-exact L/R split:** mono or stereo input, Unicode paths and truncation detection.
- **Navigable spectrogram and waveform:** per-channel caching, overview, zoom, pan, selection and display-only vertical scale. Single-sample peaks and antiphase channels are preserved separately.
- **Profile denoising, spectral masks and residual:** versioned channel profiles, smooth rectangular spectral gain, overlap-add reconstruction and cooperative cancellation. The residual is `original − treated`.
- **Projects and history:** atomic `.oar.json` save, persistent markers and regions, legacy migration, editing undo/redo and rejection of embedded export paths. Undo history is session-only.
- **Local AI foundation and benchmarks:** model manifest verification and a speech adapter/fallback exist as foundations. Bundled example hashes are placeholders: actual models and their licenses must be verified and evaluated before claiming working AI enhancement.

A historical 60-minute spectrogram benchmark reported 1.09 s cold open, 61.8 ms cached zoom p95 and 11.9 MiB traced peak. A separate synthetic waveform pan benchmark reported p95 101.24 ms on the measured workload. These are different tests, not guarantees of Studio responsiveness; see [validation](docs/continuation-validation.md).

## Usage

Run from the repository root with Python 3.12+. `audio.py spectrum` uses FFmpeg. MP4 export requires both `ffmpeg` and `ffprobe` on `PATH`.

### Windows Studio

Open **Abrir Studio.cmd** or run:

```powershell
python studio.py
```

Use **Language** in the Studio header to switch between Portuguese, English and Simplified Chinese. See the [Studio design guide and screenshots](DESIGN.md).

Open mono/stereo audio (PCM16/24/32 WAV directly, edited and exported at the source bit depth; float WAV, FLAC, MP3, M4A/AAC, Ogg/Opus and AIFF with `ffmpeg` and `ffprobe` on `PATH`, converted into a cached 24-bit PCM working copy that never touches the original; listening previews play at 16-bit), navigate the overview and spectrogram or waveform, zoom to a frame selection, create/rename/delete/listen/export regions, apply profile noise reduction or a spectral mask, compare original/treated/residual, and undo/redo edits. Save or reopen `.oar.json` projects and export to a new WAV.

**Export MP4** takes an MP4 and a pre-aligned, full-length mono or stereo PCM16 or PCM24 WAV. It works without an open project. Studio copies the picture bitstream and timestamps, encodes AAC at 48 kHz and measures the decoded true peak. It corrects excessive peaks and remeasures to meet the −1 dBTP ceiling. Studio verifies the delivered picture and AAC packets and reports the detected offset against the WAV. If the source MP4 has audio, Studio also checks it against the WAV and rejects detected mismatch or inconclusive alignment. With no reference audio, only WAV-to-export alignment is measured. This export does not realign audio or inspect lip sync. Use **Cancel** or `Esc` during export.

### CLI

```powershell
python audio.py split entrada.wav canais
python audio.py spectrum entrada.wav espectrogramas
python audio.py denoise entrada.wav limpa.wav --profile-start 0.1 --profile-end 0.8 --db 12
python audio.py denoise entrada.wav limpa.wav --profile-start 0.1 --profile-end 0.8 --db 12 --residual residuo.wav
```

### Tests and benchmark

```powershell
python -m unittest discover -s tests -v
python test_audio.py
python -m benchmarks.run --out test-output/bench-local
```

## Roadmap

| Milestone | Scope | State |
|---|---|---|
| P0 | Reproducible baseline and seeded fixtures | Foundation available |
| P1 | Block reading, bit-exact split and navigation | Implemented; performance validation continues |
| P2 | Profiles, masks, residual, projects and history | Implemented; integrated testing continues |
| P3 | Local speech AI | Adapter foundation; real weights and evaluation pending |
| P4 | Windows portable build, CI and beta | Planned |
| P5 | Two stems, clipping repair and balanced remix | Research and validation pending |

See the [engineering plan](docs/superpowers/plans/2026-12-07-open-audio-restore.md), [consolidated plan](docs/superpowers/plans/2026-12-08-arquitetura-seguranca-orquestracao.md), and [validation report](docs/continuation-validation.md).

## Contributing

We welcome contributions in audio, DSP, local AI, listening tests, benchmarking and Windows packaging. Read [CONTRIBUTING.md](CONTRIBUTING.md) for architecture, open areas, privacy and quality rules. Use authorized or synthetic recordings and avoid committing private audio.

## License

MIT. Preserve the copyright notice and license when redistributing.
