# Masterização: medidor, de-esser, limitador e dither

Ferramentas de linha de comando em `master.py`, motor em `oar/mastering/`. Tudo roda local, em NumPy, por blocos (memória limitada) e **nunca sobrescreve o original**: o resultado vai para um arquivo novo, com opção de gravar o resíduo (o que foi removido ou somado).

Ainda não há botão no Studio. A integração na interface vem depois da validação de ouvido com gravações reais.

## Uso

```powershell
# Medir (BS.1770-4 / EBU R128)
python master.py measure mix.wav
python master.py measure mix.wav --target streaming --json   # mostra o ganho até -14 LUFS e o true peak previsto

# De-esser em voz, gravando também o que foi tirado
python master.py process voz.wav voz-deess.wav --deess --residual sibilancia.wav

# Master para streaming: -14 LUFS, teto -1 dBTP, entrega em 16 bits com dither
python master.py process mix24.wav master16.wav --deess --target -14 --ceiling -1 --bits 16
```

Presets de `--target`: `streaming` (-14), `podcast` (-16), `ebu-r128` (-23), ou qualquer número em LUFS. Com `--target`, o limitador entra sozinho e o programa refaz o ganho até 3 vezes para cair a até 0,2 LU do alvo (o limitador tira um pouco de loudness quando trabalha).

Opções do de-esser: `--deess-low/--deess-high` (banda, padrão 5–10 kHz), `--deess-threshold` (dBFS RMS da banda, padrão -30), `--deess-ratio` (4), `--deess-max` (redução máxima, 10 dB). Limitador: `--ceiling` (dBTP, -1), `--lookahead` (ms, 1,5), `--release` (ms para recuperar 6 dB, 100), `--gain` (dB antes do limitador).

## O que cada peça faz

| Peça | Arquivo | Como funciona |
|---|---|---|
| Medidor | `oar/mastering/loudness.py` | Filtro K (BS.1770) recalculado para qualquer taxa; blocos de 400 ms com 75 % de sobreposição; gates absoluto (-70 LUFS) e relativo (-10 LU); LRA pela EBU Tech 3342; *true peak* com sobreamostragem 4x (2x a 96 kHz, nenhuma a 192 kHz). |
| Dither | `oar/mastering/dither.py` | TPDF de ±1 LSB do formato de destino, **só quando a exportação perde bits** (24→16, 32→24). Exportar na mesma profundidade continua bit a bit idêntico. Silêncio digital continua zero. Determinístico. Vale também para `RenderRequest(sample_width=...)` do motor de restauração. |
| De-esser | `oar/mastering/dynamics.py` | Banda dividida com passa-banda de fase linear: só a banda de sibilância é atenuada, o resto do sinal fica intacto. Detecção RMS estéreo-ligada em quadros de 32 amostras, ataque 1 ms, liberação 60 ms. Abaixo do limiar, a saída é idêntica à entrada. |
| Limitador | `oar/mastering/dynamics.py` | *Lookahead* com mínimo deslizante + média móvel (o ganho já está baixo quando o pico chega), liberação em dB/s constante, estéreo-ligado. O pico é estimado por dois interpoladores (8x preciso e o 4x do medidor BS.1770) e o limitador obedece ao maior. Abaixo do teto, a saída é idêntica à entrada. |

## Validação (testes automatizados)

| Item | Referência | Resultado |
|---|---|---|
| Coeficientes do filtro K a 48 kHz | Tabela da BS.1770-4 | Iguais até 1e-9 |
| EBU Tech 3341, casos 1–5 e 9 (integrado, momentâneo, curto prazo) | ±0,1 LU | Dentro (ex.: caso 1 = -22,99 LUFS) |
| EBU Tech 3342, casos 1–4 (LRA 10, 5, 20, 15 LU) | ±1 LU | 10,0 / 5,0 / 20,0 / 15,0 |
| *True peak* de senos entre amostras (fs/4 a 45°, 8/16/19 kHz) | +0,2 / -0,4 dB | Dentro |
| ffmpeg `ebur128` em ruído modulado (48 k estéreo, 44,1 k mono, 96 k, 16 k) | — | I e TP iguais a ±0,1; LRA a ±0,2 |
| Limitador, teto -1 dBTP com +12 dB de ganho (44,1/48/96 kHz, mono e estéreo) | Medidor do projeto | ≤ -1,0 dBTP |
| Limitador, reconstrução ideal (FFT 16x em ruído de banda limitada) | — | ≤ -0,95 dBTP |
| Limitador, ffmpeg `ebur128` em espectro de música (ruído rosa, +10 dB) | — | ≤ -1,0 dBTP |
| De-esser em sibilância sintética (5,5–8,5 kHz) | — | -5 a -10 dB na banda; voz abaixo de 3 kHz alterada < -50 dB |
| Dither: tom de -104 dBFS em fonte 24 bits exportada em 16 bits | — | Sem dither some; com dither preservado (ganho 1,0 ± 0,1) |
| Independência do tamanho de bloco | — | Medidor, de-esser, limitador e dither dão o mesmo resultado |

Os WAVs oficiais da EBU não puderam ser baixados no ambiente de desenvolvimento; os casos foram sintetizados a partir das definições publicadas. Rodar os arquivos oficiais no Windows é um teste pendente.

## Desempenho

Medido em CPU Xeon de 4 núcleos (Linux), WAV 24 bits estéreo 48 kHz:

| Operação | RTF | 10 min de áudio |
|---|---|---|
| `measure` | 0,013 | ~8 s, pico de ~110 MB de RAM |
| `process --deess --limit` (1 passada + 2 medições) | 0,11 no total | ~66 s, pico de ~185 MB de RAM |
| `process --deess --target -9` (2 passadas de mira + final) | 0,30 no total | ~178 s |

O processamento grava o resultado em arquivo temporário ao lado da saída, então a memória não cresce com a duração. Com `--target` podem ser até 4 passadas (3 de mira + a final); é o modo mais lento e o primeiro candidato a otimização.

## Limites conhecidos (sem maquiagem)

- **ffmpeg pode ler até +0,3 dB acima do teto em ruído branco de banda cheia.** O interpolador do ffmpeg superestima conteúdo denso perto de Nyquist. Em espectro de música o teto se mantém. Se a entrega for checada com ffmpeg e o material for muito brilhante, use `--ceiling -1.3`.
- O medidor segue a BS.1770 com sobreamostragem 4x: em conteúdo perto de Nyquist pode errar até ~0,5 dB para baixo, como qualquer medidor 4x. O limitador usa um detector 8x mais preciso por isso.
- WAV float com picos acima de 0 dBFS é convertido para PCM 24 bits na entrada (cópia de trabalho) e esses picos são cortados antes da medição.
- Só mono e estéreo. Sem 5.1.
- De-esser e limitador ainda não foram avaliados de ouvido em gravações reais. Os parâmetros padrão são pontos de partida, não presets finais.

## Créditos

Ideias consultadas em [storytold/soundcraft](https://github.com/storytold/soundcraft) (MIT/Apache-2.0): `crates/dsp/src/meter.rs`, a regra de dither condicional e `dynamics.rs`. Nenhum código foi copiado; as implementações seguem as normas publicadas (ITU-R BS.1770-4, EBU R128, EBU Tech 3341/3342) e estruturas clássicas de processamento.
