# Four voices, three cameras: planning and recovering fragmented audio

[Português](gravacao-multicamera-hollyland.md) · [English](recording-multicamera-hollyland.en.md) · [简体中文](recording-multicamera-hollyland.zh-CN.md)

![Illustration of a multicamera interview using wireless microphones](assets/captacao-multicamera.webp)

An interview with four people, three cameras and wireless microphones can become complicated in post-production. When pairs of voices are sent to separate cameras, the editor must identify, align and compare independent recordings before cleaning them.

This guide adapts the supplied scenario: Sony on the left, Canon in the center, iPhone on the right and four voices distributed across two receivers. The microphones are **Hollyland**. The exact models, settings and measurements were not supplied, so drift, clipping and comb filtering must be verified in the actual files. [open-audio-restore](https://github.com/theobarros22/open-audio-restore) helps inspect and process local WAV files; multicamera editing and alignment between recorders remain tasks for the editor.

## 1. Map the audio path before recording

```mermaid
flowchart LR
  A[Person 1] --> T1[Transmitter 1]
  B[Person 2] --> T2[Transmitter 2]
  C[Person 3] --> T3[Transmitter 3]
  D[Person 4] --> T4[Transmitter 4]
  T1 --> R1[Receiver A]
  T2 --> R1
  T3 --> R2[Receiver B]
  T4 --> R2
  R1 --> S[Sony: file A]
  R2 --> C2[Canon: file B]
  I[iPhone: picture and guide audio] --> E[Multicamera edit]
  S --> E
  C2 --> E
```

This diagram describes a possible arrangement, not proof of which inputs, modes or backups were active. For each take, record the person, transmitter, receiver, camera, channel, sample rate and available backups. Label cards and preserve originals.

Two channels do **not guarantee two isolated voices**: receiver mode, camera input, cable and recording configuration all matter. For example, Hollyland documents stereo, mono and safety-track modes for the LARK MAX; this example does not identify the model used in the actual shoot. [Hollyland: LARK MAX audio modes](https://www.hollyland.com/support/faq/lark-max/audio-2)

**Identification test:** record ten seconds with each participant speaking their name separately. Listen to each channel of the file recorded by the camera. If both channels contain the same mix, splitting produces two copies rather than separate voices. Check the [Hollyland product comparison](https://www.hollyland.com/en/wireless-microphone-comparison) and the specific manual for internal recording, safety tracks and channel modes.

## 2. Understand synchronization and measure drift

![Conceptual diagram comparing independent and centralized audio recording](assets/sync-multitrack.webp)

*The image is illustrative: 47,998 Hz is hypothetical, not a measurement. “Perfect phase”, “zero drift”, “prevents comb filtering” and “uniform noise floor” are not technical guarantees. Independent sources can stay adequately aligned for a take; a common reference does not eliminate acoustic differences or guarantee phase coherence or synchronization with independent cameras.*

Three differences can coexist:

1. **Initial offset:** one recording starts earlier; align a visible and audible clap or slate.
2. **Drift:** independent recorders may advance at slightly different rates, changing the error over the take.
3. **Acoustic and signal-chain delay:** sound travels different distances, and transmitters, receivers and inputs may add different delays.

A nominal 48 kHz rate does not establish identical physical clocks, nor prove that a camera recorded at 47,998 Hz. As a mathematical example only, a constant difference of two samples per second accumulates 2,400 samples in 20 minutes, or approximately 50 ms at 48 kHz. Actual drift must be measured.

Align a clear event near the beginning and compare another near the end. If offsets match, a fixed alignment may suffice. If the offset grows, measure both positions and use the editor's time adjustment or resampling, checking intermediate points and the end. Noise, edits and ambiguous events can mislead automatic correlation; verify by listening and inspection.

Timecode helps identify corresponding positions, but by itself does not prove sample clocks are physically locked. Compatible clock synchronization can prevent drift between compatible devices; verify actual connections and test on set. [Sound Devices: synchronizing recorders](https://support.sounddevices.com/hc/en-us/articles/44141193080987-Syncing-the-788T-with-External-Video-and-Audio)

## 3. Lavalier bleed and comb filtering

A voice can reach several microphones. Summing similar recordings with relative delay can reinforce or attenuate frequencies, creating a hollow tone. This can happen even with one recorder because sound reaches microphones at different times and reflects around the room. Drift can change the relationship over time but is not a prerequisite. [Shure: microphone techniques](https://www.shure.com/damfiles/default/global/documents/publications/en/performance-production/microphone_techniques_for_recording_english.pdf-bb0469316afdb6118691d2f3f5e3ff01.pdf)

- Favor the microphone closest to the active speaker and gently reduce the others while preserving natural transitions and reactions.
- Listen to the sum in stereo and mono, and compare isolated microphones. Avoid opening all four lavaliers equally by default.
- Check delay or polarity adjustments across several passages. Polarity inversion can help some cases but does not generally fix arrival-time differences or reverberation.
- Steady noise, room echo and comb filtering are different problems. Profile denoising does not guarantee dereverberation or restoration of cancellations already printed in a mix.

## 4. Practical on-set protocol

1. **Map the equipment:** confirm Hollyland model, connectors, mono/stereo/safety mode, camera connections, internal recording and duration. Capabilities differ between models.
2. **Isolate voices where possible:** prefer four isolated tracks in a compatible multitrack recorder. A common recorder prevents clock divergence between its tracks, but not wireless-chain delay or acoustic bleed.
3. **Set levels and monitor:** place the microphones, check clothing noise, speak at expected interview level and listen to recorded output on headphones. Avoid overload throughout the chain.
4. **Test channels:** record individual identification and verify L/R in the camera file. A safety track helps only if recorded and not already clipped upstream.
5. **Mark beginning and end:** use a visible and audible slate or clap where appropriate, with consent. Extra markers help assess long-take drift. Record guide audio on other cameras when possible.
6. **Confirm backups:** where internal recording is available, confirm it is running and play back a sample.

Centralization, markers and monitoring reduce risk, but cables, radio, placement, room acoustics and operation still matter.

## 5. Recovery with open-audio-restore

![Conceptual illustration of an audio restoration interface](assets/open-audio-restore.webp)

*The interface is conceptual, its displayed code is not executable, and “zero latency” is not a product guarantee. Runtime depends on the file, hardware and operation.*

### Before processing

1. Back up and label the originals, including camera files and transmitter recordings.
2. In the video editor, identify voices and channels, align the beginning and check middle/end points. Correct drift only when measured.
3. Prepare a mono or stereo PCM16 WAV copy if needed. The current reader accepts that format; other formats or bit depths need external conversion. Keep the source and document conversion.
4. For a stereo file with genuinely separate voices, split without altering PCM16 channel samples:

```powershell
python audio.py split entrada-estereo.wav canais
```

### Inspect and reduce noise cautiously

In Studio, navigate the overview and detail, select representative noise, set **Redução (dB)** and click **Reduzir ruído**. This learns the profile and starts processing. Listen to the treated passage and compare the source. A time-frequency mask can address suitable localized problems.

Example CLI request for noise between 0.1 and 0.8 seconds:

```powershell
python audio.py denoise entrada.wav limpa.wav --profile-start 0.1 --profile-end 0.8 --db 12 --residual residuo.wav
```

These values are examples, not universal settings. The selected interval must exist, be long enough and represent the noise without significant speech. A contaminated profile can remove wanted audio; the software does not promise to detect all contamination.

The local project offers per-channel visualization, PCM16 split, profiles, spectral masks, regions, preview and residual. **It does not automatically synchronize multiple recorders, recover isolated voices from a sum, or guarantee removal of echo, comb filtering or clipping.** Speech AI and stems require verified models and separate evaluation; development manifests are not approved weights.

### Listen critically to the residual

The residual is `original − treated`, aligned to the same request. Listen for consonants, breathing, ambience or other material that should remain. If speech is clearly audible, reconsider strength and profile; a small amount of speech in the residual alone does not prove the final result is bad. Compare the final output in context at similar volume.

### Deliver and check

Export to a new destination, check sample rate, channels and duration, and listen to beginning, middle and end. Keep the original WAV, project and exports identified. Verify final multicamera sync in the video editor against picture.

## Status and next steps

The project remains in development. Navigation, caches, project security and render publication have tests; see the [validation report](continuation-validation.md) and [experiment log](experiments-log.md) for results and limits. Benchmarks are specific to their tested workload and do not establish latency for every Studio interaction.

Potential improvements include alignment analysis between sources, bounded-memory rendering, leakage measurement, antiphase/clipping diagnostics and evaluated speech or stem models. Each requires implementation and tests before being described as complete.
