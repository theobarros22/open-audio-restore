# Show v6 — montagem do MP4 e verificação / MP4 mux and validation / MP4 封装与验证

| Verificação / Check / 检查 | Resultado / Result / 结果 |
| --- | --- |
| Imagem / Picture / 画面 | H.264 do v4, 1920 × 1080, 24000/1001 fps. Os registros SHA-256 e os tempos dos 107.292 pacotes de vídeo coincidiram. |
| Áudio / Audio / 音频 | Uma faixa AAC estéreo a 48 kHz, configurada para 384 kb/s. Antes da montagem, a faixa corrigida mediu −14,1 LUFS integrados e −1,0 dBTP. |
| Duração / Duration / 时长 | 4.474,9705 s. Vídeo e áudio começam no tempo zero. O áudio ocupa 214.798.584 amostras por canal. |
| Sincronia / Timing / 同步 | 0 ms de desvio detectado nas 11 janelas do MP4 entregue contra o WAV final. |

## Português

### Copiar a imagem do v4

Usar a primeira faixa de vídeo do v4 e a primeira faixa de áudio do AAC preparado a partir do WAV. A seleção explícita remove a faixa de áudio antiga da montagem. `-c copy` copia os pacotes comprimidos de ambas as faixas. O comando usa a escala de tempo de vídeo de 24.000 unidades por segundo e a escala do contêiner de 48.000 unidades por segundo para representar a duração fracionária desta entrega. Evitar `-shortest` quando os dois arquivos já têm a duração correta. Conferir o início e a duração de cada faixa com `ffprobe`.

Gerar registros `framehash` da origem e do arquivo de entrega, ambos com `-c:v copy`. Cada registro contém DTS, PTS, duração, tamanho e SHA-256 do pacote comprimido. Comparar os registros completos prova a identidade do fluxo de vídeo e da sua temporização na mesma base de tempo. Esse teste é mais específico do que comparar resolução, número de quadros ou o hash do contêiner, que mudou com a troca de áudio.

### Corrigir os picos produzidos pelo AAC

O WAV de 24 bits mediu −14,0 LUFS e −1,1 dBTP. A primeira conversão para AAC a 384 kb/s manteve −14,1 LUFS, mas a medição após decodificar o AAC identificou um pico real de +0,2 dBTP. Uma primeira redução pontual levou o máximo a −0,2 dBTP. O pico mais forte continuava perto de 47:32,24, e a segunda passagem ampliou a correção nesse transiente.

1. Ler as medições `FTPK` por canal nos relatórios do primeiro AAC e da primeira correção. Selecionar as janelas de 100 ms cujo maior pico foi de −1,0 dBTP ou mais. O resumo `True peak` da medição é o critério de aceite final, enquanto as janelas identificam onde agir.
2. Aplicar a correção à cópia em ponto flutuante que alimenta o encoder, lendo o WAV original. Para cada janela selecionada, usar uma rampa de cosseno entre `t−0,46 s` e `t−0,22 s`, manter a redução até `t+0,10 s` e voltar à unidade em `t+0,34 s`. `t` é o tempo mostrado pelo medidor no fim aproximado da janela. Usar a maior redução quando duas janelas se sobrepõem. Nesta gravação, a segunda passagem usou `p + 1,7 dB` de redução para um pico `p` abaixo de −0,5 dBTP e `p + 3,2 dB` para os picos maiores. Foram 39 registros de medição candidatos, incluindo sobreposições, e a maior redução nominal foi de 3,4 dB.
3. Codificar novamente a partir do WAV com essa envoltória e medir a faixa AAC inteira após decodificação. O resultado aceito foi −14,1 LUFS e −1,0 dBTP. O WAV de entrega permaneceu intacto. Os valores da envoltória vieram deste material e podem precisar de ajuste em outra gravação ou com outro encoder.

### Verificar a sincronia no MP4 entregue

Decodificar a própria faixa AAC do MP4 em 11 janelas de oito segundos e ler o WAV final nos mesmos índices de amostra. As janelas começaram em `00:10`, `02:30`, `11:30`, `19:00`, `30:00`, `39:00`, `48:00`, `57:00`, `66:00`, `71:40` e `74:15`. Após converter os dois trechos para mono, reamostrar de 48 para 12 kHz e filtrar de 150 a 3.600 Hz, localizar por correlação cruzada normalizada o maior pico na faixa de ±500 ms. Repetir nas duas metades de cada janela para verificar consistência local.

A checagem exige correlação de pelo menos 0,25 e deslocamento de até um quadro a 24000/1001 fps, cerca de 41,7 ms. Nenhuma das 11 janelas indicou deslocamento. A resolução da medição foi de aproximadamente 0,083 ms. O WAV já havia sido conferido contra o áudio do v4, e o fluxo de vídeo do v6 foi verificado pacote por pacote. O procedimento mede alinhamento de faixas e não avalia visualmente movimentos labiais.

## English

The v6 MP4 maps the v4 H.264 video track and the corrected AAC track explicitly, then copies both bitstreams. The source and delivered file have identical video packet SHA-256 records, sizes and timestamps for all 107,292 packets. Both tracks start at zero and last 4,474.9705 seconds.

The untouched PCM24 master measured −14.0 LUFS and −1.1 dBTP. The first AAC encode produced a +0.2 dBTP peak, and the first targeted correction reduced it to −0.2 dBTP. The final pass used decoded AAC peak readings to apply short, cosine-ramped gain reductions around affected windows on the encoder input only. The largest adjustment was 3.4 dB. The AAC passed a full-program scan at −14.1 LUFS and −1.0 dBTP before stream copy into the MP4.

The delivered MP4's decoded audio was compared directly with the WAV in eleven eight-second windows, using mono correlation at 12 kHz and two four-second checks per window. The maximum detected offset was 0 ms. This measures soundtrack alignment, with a separate visual check required to assess lip sync.

## 简体中文

v6 MP4 明确选取 v4 的 H.264 视频轨道和修正后的 AAC 音轨，通过流复制完成封装。源文件与交付文件的 107,292 个视频包在 SHA-256、大小和时间戳上均一致。音视频轨道均从零开始，时长同为 4,474.9705 秒。

24 位 WAV 母带的测量值为 −14.0 LUFS 和 −1.1 dBTP。第一次 AAC 编码产生了 +0.2 dBTP 的峰值，首次局部修正后降至 −0.2 dBTP。最终根据解码后的 AAC 峰值测量，在编码器输入的相关位置使用短余弦渐变调整增益，最大衰减为 3.4 dB。完整 AAC 音轨经测量为 −14.1 LUFS 和 −1.0 dBTP，随后原样封装到 MP4。交付的 WAV 母带保持原样。

在交付版 MP4 解码后，选取 11 个八秒窗口与 WAV 比对，并对每个窗口的两个四秒片段复核。以 12 kHz 单声道数据做互相关分析，检测到的最大偏移为 0 毫秒。此检查用于确认音轨时序，唇形同步需另行观察。

## Example commands / Comandos / 示例命令

These examples use placeholder names. Prepare and measure `audio-v6.m4a` before muxing. `-moov_size` reserves header space at the start for this example. If using different material, size the reservation for the track layout or use `-movflags +faststart`.

```sh
ffmpeg -nostdin -i audio-v6.m4a -af ebur128=peak=true -f null -

ffmpeg -nostdin -n -i v4.mp4 -i audio-v6.m4a \
  -map 0:v:0 -map 1:a:0 -map_metadata 0 -map_chapters 0 -c copy \
  -video_track_timescale 24000 -movie_timescale 48000 -moov_size 8388608 v6.mp4

ffprobe -v error -show_entries stream=codec_type,codec_name,start_pts,time_base,duration_ts,nb_frames -of json v6.mp4
ffmpeg -v error -nostdin -n -i v4.mp4 -map 0:v:0 -c:v copy -f framehash -hash sha256 v4.framehash
ffmpeg -v error -nostdin -n -i v6.mp4 -map 0:v:0 -c:v copy -f framehash -hash sha256 v6.framehash
cmp v4.framehash v6.framehash
```

This case study contains methods and aggregate results. The production MP4 and WAV remain in local project storage.
