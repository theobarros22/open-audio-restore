# Field notes — restoring a live concert from its sources

| Item | Tested case |
| --- | --- |
| Delivery target | Stereo PCM24 at 48 kHz, 214,798,584 frames, 74 min 34.9705 s |
| Mix sources | Phase-corrected console recording for vocals, console and stage-camera recordings for instruments |
| Separation | Local Demucs `htdemucs`, four stems, with contextual padding |
| Mastering target | −14 LUFS integrated, true peak at or below −1 dBTP |
| Evidence | Two approved 20-second comparisons and one verified full PCM24 master. |

## Português

O teste partiu das gravações originais. A voz veio do stem vocal da mesa e os instrumentos combinaram a mesa com o áudio da câmera de palco. A separação foi feita com Demucs local e o tratamento, com scripts de DSP do show e FFmpeg. Este caso documenta uma aplicação real e aponta requisitos para o Studio, que não executou essa cadeia em PCM24.

1. **Reconstruir a timeline.** Reutilizar o mapa auditado, com intercepto de 2,7494 s e deriva da mesa de +64,07 ppm. Selecionar os intervalos em amostras e manter a duração exata do vídeo. Processar a mesa em blocos de até 120 s com 2 s de contexto. Sobrepor 20 ms de áudio real no mesmo ponto da timeline. Fazer fade sobre uma região ainda vazia produz uma queda. O teste sintético conferiu nível na costura e duração exata.
2. **Restaurar antes de separar.** O diagnóstico desta mesa encontrou canais quase invertidos. A combinação `0,5 × (L − R)` recuperou o sinal útil. Verificar a polaridade antes de aplicar a fórmula em outro material. O `declip_deep` interpolou regiões candidatas com spline cúbica e deixou folga de pico. Áudio ceifado só pode ser estimado. Separar em voz, bateria, baixo e outros com Demucs `htdemucs` e guardar os quatro stems para poder revisar a mixagem sem repetir a inferência.
3. **Dar clareza à voz.** Usar passa-altas de ordem 3 em 105 Hz e cortes em 250 Hz (−2,8 dB, Q 1,3) e 460 Hz (−2,0 dB, Q 1,5). Controlar dinamicamente 1,75–3,45 kHz e 3,30–5,20 kHz, depois usar de-esser em 5,8–9,8 kHz. Nivelar com dois estágios (4:1, ataque 4 ms, release 60 ms e 2,2:1, ataque 30 ms, release 240 ms) e nivelamento de frases. A cadeia existente realçava 1,45 e 3,1 kHz, tinha uma prateleira de +2,6 dB em 10,2 kHz e ambiência curta. O remix acrescentou controle em 200–400 Hz, referência 600–1.400 Hz, limiar relativo −3 dB, razão 2:1, máximo 2,5 dB de corte, ataque 25 ms, release 150 ms, seguido de +1,5 dB em 3,1 kHz (Q 1), além do +1 dB que já existia ali.
4. **Dar presença aos instrumentos.** Nos pontos cobertos pela câmera, usar os stems instrumentais dela e a base da mesa, com os ganhos e transições da versão de referência. A versão aprovada subiu os instrumentos em 2 dB relativos à voz sobre a primeira proposta e acrescentou +0,8 dB em 3,5 kHz (Q 0,9) ao bus instrumental. Atenuar o canal lateral abaixo de 120 Hz e adicionar 20% do lateral filtrado acima de 300 Hz. Conferir em mono e ajustar o ganho dos instrumentos escutando voz, metais e bateria juntos.
5. **Masterizar e verificar.** Manter o pré-master em ponto flutuante. Medir o programa inteiro, aplicar ganho e limitar com processamento a 192 kHz. Compensar o atraso do limitador e retornar a 48 kHz. Medir LUFS integrado e pico real no WAV exportado, um limite de amostras ou `tanh` não prova um teto de dBTP. Conferir PCM24, estéreo, frame count e alinhamento em várias janelas contra a faixa incorporada ao MP4.

## English

The test used source recordings and an audited timeline. Console audio provided the vocal stem. Console and stage-camera stems provided the instruments. Correct verified polarity errors before declipping and separation, then keep the four stems for revisions. Clean up the vocal low mids, tame harshness and sibilance dynamically, level phrases, and add modest presence. The approved revision raised the instruments 2 dB relative to the first mix and added 0.8 dB at 3.5 kHz to the instrument bus. Keep low-frequency side energy down and check mono compatibility after widening the upper range. The result came from the show's DSP scripts, local Demucs and FFmpeg. It does not establish PCM24 support in Studio.

## 简体中文

本次测试从原始录音和经过核对的时间线开始。人声来自调音台分轨，乐器来自调音台和舞台摄像机录音。先确认并修正极性问题，再处理削波、分离并保留四个分轨。对人声进行低中频清理、动态抑制刺耳频段与齿音、乐句电平调整和适度的临场感提升。获认可的版本将乐器相对于人声提高了 2 dB，并在乐器总线的 3.5 kHz 处提升 0.8 dB。衰减低频侧声道并检查单声道兼容性。此流程由演出项目的 DSP 脚本、本地 Demucs 与 FFmpeg 完成。Studio 的 24 位处理仍需单独验证。

## Measurements / Medições / 测量

| Window | Integrated loudness | True peak | Duration |
| --- | ---: | ---: | ---: |
| 11:30 approved remix | −14.0 LUFS | −1.4 dBTP | 960,000 frames |
| 30:00 approved remix | −14.0 LUFS | −1.2 dBTP | 960,000 frames |
| Original WAV versus audio embedded in the v4 MP4 | — | — | 11 windows, 0.0 ms detected lag |

**Full master.** An independent EBU R128 scan of the exported WAV measured **−14.0 LUFS integrated** and **−1.1 dBTP**. The stereo PCM24 export contains **214,798,584 frames at 48 kHz**. Direct comparison with the AAC already embedded in the v4 MP4 found **0 ms detected offset** in 11 eight-second windows from 00:10 to 74:15, at 12 kHz correlation resolution. This measurement checks alignment to the video's existing soundtrack. Visual lip sync is a separate check.

**Master completo.** O WAV exportado mediu −14,0 LUFS integrados e −1,1 dBTP. A comparação direta com o áudio do vídeo v4 encontrou 0 ms de desvio detectado em 11 janelas.

**完整母带。** 导出的 WAV 实测为 −14.0 LUFS（综合响度）和 −1.1 dBTP。在 11 个时间窗口中，与 v4 视频内嵌音轨对比，未检测到时间偏移。

The float premix contained isolated high transients. The final true-peak measurement was taken after oversampled limiting, the return to 48 kHz and PCM24 export. Six saved console blocks were reused after a restart. All 38 console blocks and 37 stage-camera clips contributed to the completed render.

```sh
ffprobe -v error -select_streams a:0 -show_entries stream=codec_name,sample_rate,channels,duration_ts -of json master.wav
ffmpeg -hide_banner -nostats -i master.wav -af ebur128=peak=true -f null -
```

[MP4 v6 — montagem, picos do AAC e sincronia / mux and validation / 封装与验证](live-show-v6-mp4.md)

## Product lessons / Aprendizados para o produto / 产品经验

- Preserve PCM24 without forcing users to make a PCM16 copy for processing or measurement.
- Keep time in frames, preserve source files, and validate actual overlap on long renders. Retain per-block checkpoints and validate stem size and format before reusing them.
- Store a validated report with input and output format, duration, elapsed processing, full-program loudness, true peak and timing windows. Use synthetic fixtures for reproducible public examples.
- Keep scratch volume selectable. During this test, the same write probe ran about 2 MB/s on the busy project disk and 32 MB/s on a second data disk. This is a single diagnostic observation during a render.
- Keep source media, extracted stems, working paths, model weights and render logs with private project storage.
