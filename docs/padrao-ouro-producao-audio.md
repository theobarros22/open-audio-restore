# Padrão Ouro de Produção — Áudio, Restauração e Sincronia (Casos Reais Validados)

> Registro vivo das técnicas de áudio, restauração, separação de stems, sincronia multicâmera e masterização validadas em produção real, para servirem de referência direta e base de evolução do **open-audio-restore**.

---

## Caso 1 — Entrevista Multicâmera / Multimic (*Coluna da Gente — Salgueiro*, 49:28)

**Cenário:** 4 pessoas em linha com 2 receptores sem fio (`Canon` e `iPhone`) + gravadores de ambiente/câmeras laterais com SNR baixo.  
**Resultado validado:** `-16,3 LUFS`, True Peak `-1,1 dBFS`, sincronia labial `< 1,2 ms` em 5 pontos (`02:20` a `45:00`), zero filtro pente.

### Pipeline validado em 8 etapas
1. **Descartar ambiente/distante:** usar apenas os receptores de fala direta; nunca misturar gravador de mesa ou câmera lateral de SNR baixo.
2. **Blocos de `120 s` (`pad = 2,0 s`) com `GCC-PHAT` por bloco (`150–3500 Hz`, `z >= 6.0` + fallback `last_lags`) e `shift_frac` sub-amostra:** corrige *clock drift* real ao longo de 50 min (ex.: `Canon -9,1 → +14,4 ms`, `iPhone -48,0 → +5,5 ms`).
3. **Limpeza vocal individual por receptor em GPU (`Demucs htdemucs --two-stems=vocals` + `bg_mix = 0.08`):** limpa cada receptor **antes** da escolha de microfone, preservando 8% de ambiência natural.
4. **HPF `85 Hz` + Equalização Tonal Adaptativa (`2,0 s` janela, `1,0 s` hop, `clamp ±6 dB`):** elimina o degrau de timbre entre receptores diferentes.
5. **Calibração por fala direta (`p95 → -18 dBFS`, trava `±14 dB`) + Viterbi 1-mic-por-vez (`hop 0,20 s`, `300–3500 Hz`, custo de troca `3,5 dB`, crossfade `sin/cos 35 ms`):**
   - **Proibido somar 2 mics simultaneamente (Dan Dugan simples):** atraso acústico físico (`~1,14 ms`) gera filtro pente metálico.
   - **Proibido pontuar por `rms - p15` sem calibrar `p95`:** induz troca para o mic errado quando um receptor tem piso de ruído menor.
6. **Channel Strip Broadcast:** `dialogue_rider (±8,5 dB)` → `de_esser (5,5–9,5 kHz, max 6,5 dB)` → `compress` rápido (`-26 dB`, `3:1`, `12/90 ms`) → `compress` nivelador (`-28 dB`, `1.8:1`, `50/320 ms`) → `de_esser` leve (`max 4,0 dB`) → `early_reflections (-28 dB)` → RMS `-22 dBFS`.
7. **Costura exata sem deriva acumulada:** posicionar cada bloco pelo índice exato de amostra `i0 = int(round((t0 - ent_ini) * SR))` com micro-fade de `15 ms` (**nunca** usar `pos += take - xf_blk`, que acumula `-1,2 s` em 50 min).
8. **Masterização `-16,0 LUFS / -1,1 dBTP` com vinhetas limitadas isoladamente (`0.88 * tanh`):** evita que picos de vinheta derrubem o loudness da entrevista inteira.

---

## Caso 2 — Show ao Vivo Multimic (*Show Campo de São Bento*, 1h14m35s)

**Cenário:** Câmera fixa 4K (`A 7IV`, longe do palco, do outro lado do lago) + Áudio de Mesa (`DR0000_0029.wav`, fase invertida 180°, 6–12% de clipping nos primeiros 20 min, voz +18 dB acima da banda) + 40 clipes de `OSMO` próximos ao palco (somando 47,4 min).

### Técnicas validadas
1. **Detecção e correção automática de fase invertida 180°:**
   - Correlação L/R medida: `-0,9992` (em mono o áudio se anula).
   - Correção bit-limpa: `mono = 0.5 * (L - R)`.
2. **De-clipping local por spline cúbica (`declip_local`):**
   - Reconstrução de corridas ceifadas (`>= 0,992 * pico`) antes de qualquer separação por IA (14.014 corridas reconstruídas em 90 s de teste).
3. **Sincronia sub-amostra de múltiplas fontes (`GCC-PHAT`):**
   - `AUDIO MESA → A 7IV`: offset `+2,8163 s`, `36/36` blocos válidos, deriva `0,00 ppm` (`< 0,06 ms` em 74 min).
   - `OSMO → A 7IV`: 40 clipes sincronizados dentro do show (ex.: `0036` com erro `0,00 ms`, `z = 318,8`).
4. **Mix Híbrido v2 (Voz da Mesa + Banda do Osmo sem filtro pente):**
   - **Problema resolvido:** usar o áudio completo do Osmo deixava a voz distante/embolada; usar só a Mesa deixava a banda magra.
   - **Solução aprovada:** separar a **Mesa em 4 stems (`Demucs htdemucs`)** e o **Osmo em 2 stems (`--two-stems=vocals` → `no_vocals`)** na GPU.
   - **Voz:** vem **100% da MESA** (contínua, nítida, na cara).
   - **Banda:** nos trechos com Osmo, entra o **`no_vocals` do OSMO** (HPF `65 Hz`, nivelado com a banda da Mesa + `1,5 dB`, crossfade `sin/cos` de `300 ms` **apenas na camada da banda** — a voz não pisca e não há filtro pente porque a voz distante do Osmo foi removida).
5. **Tratamento profissional de câmera distante (`A 7IV`):**
   - Separação em 4 stems na GPU + EQ cirúrgica por stem (HPF `120 Hz` na voz, corte de lama/lago em `300–350 Hz`, presença vocal em `2,8 kHz +3,5 dB` e ar `8 kHz +2 dB`; punch na bateria em `80 Hz` e `4 kHz`; definição de baixo em `110 Hz`) + masterização `-14,0 LUFS / -1,0 dBTP`.

---

## Próximas integrações planejadas no `open-audio-restore`
- [ ] Módulo de detecção/correção automática de fase invertida 180° (`corr_LR < -0.8`).
- [ ] Módulo de `declip_local` (spline cúbica) no pré-processamento.
- [ ] Módulo de sincronia multicâmera `GCC-PHAT` por blocos com correção de *clock drift* e costura exata `i0`.
- [ ] Fluxo de separação 2/4 stems + mixagem híbrida (Voz fonte A + Banda `no_vocals` fonte B) com escuta de resíduo.

---

## Lições Críticas de Auditoria — Sincronia Áudio × Vídeo e `GCC-PHAT` Janelado
1. **Deriva de `-3,60 s` + repetição de cena em `ffmpeg concat` (281 segmentos):**
   - *Medição real:* cortar segmentos com `-ss` antes de `-i` (keyframe seek) e `-t` decimal acumulou `+86 frames` extras (`-0,20 s` aos `02:30` → **`-3,60 s`** aos `72:00`) e deslocou entradas de câmera em 1–3 s.
   - *Regra obrigatória:* dual-seek exato (`-ss pre -i arq -ss fino`), fronteiras quantizadas em frames inteiros (`f_a`, `f_b`), **`-frames:v (f_b - f_a)`** verificado por segmento e auditoria visual pós-render (`<= 1 frame`).
3. **Armadilha do `Demucs htdemucs` (`44.100 Hz` nativo → `+8,84%` de aceleração em timeline `48 kHz`):**
   - *Causa:* o `Demucs` sempre grava os stems em `44,1 kHz`, mesmo recebendo `48 kHz`. Ler os stems sem checar `sr_dem` acelera o áudio em `48000/44100 = +8,84%` (adiantando a voz em `~1 s` a cada 12 s).
   - *Regra obrigatória:* sempre verificar `sr_dem` e aplicar `scipy.signal.resample_poly(arr, 48000, sr_dem, axis=0)` quando `sr_dem != 48000` (validado em produção: erro labial caiu de `-828 ms` para **`-28,8 ms` / `0,6 frame`**).
4. **Render por segmentos sem perda de B-frames:** usar `trim=start=...:duration=...,setpts=PTS-STARTPTS,fps=24000/1001` + `-frames:v` + **`-bf 0`** no `h264_nvenc` para zero perda de frames nas emendas do `concat`.

## 5. Cadeia Vocal Anti-Estouro com `oar.dsp` (Evolução v5_OAR — Show Campo de São Bento)

Quando uma voz ao vivo gravada em mesa já chega com picos acima de `0 dBFS` ou saturação de pré-amp, empurrar o premix direto para um brickwall limiter amplifica os harmônicos ímpares ásperos (`2.4–5.2 kHz` e `6.2–10.5 kHz`). A cadeia aprovada em teste cego A/B/C (`-14.0 LUFS` igualados) combina separação de voz (`htdemucs --two-stems vocals`) com o motor STFT vetorizado do próprio `open-audio-restore`:

1. **Controle de Picos com Lookahead (`3 ms`) no Stem Vocal Isolado:** `ceil_db = -7.5 dBFS`, ataque rápido (`1.8 ms`), release musical (`75 ms`) — segura gritos e picos `+5 dBFS` antes da soma sem esmagar o bus master.
2. **Atenuação Dinâmica Relativa ao Corpo Vocal:**
   - Faixa de aspereza (`2.0–5.2 kHz` vs corpo `220–1000 Hz`): limiar relativo `-6.5 dB`, razão `4.5:1`, corte máximo `6.5 dB`, ataque `2 ms`, release `55 ms`.
   - De-esser (`5.8–10 kHz` vs `250–1800 Hz`): limiar relativo `-10 dB`, razão `4.0:1`, corte máximo `5.0 dB`, ataque `1.5 ms`, release `40 ms`.
3. **Polimento Espectral STFT via `oar.dsp.stream_stft` (`fft_size=2048`, `hop=512`):**
   - `BandGainStage` com janela `smooth_box_weights` (raised-cosine, zero phase ringing):
     - `2.4–4.8 kHz` (`fade=650 Hz`): `-2.6 dB` (remove areia/saturação de pré-amp)
     - `6.2–10.5 kHz` (`fade=1000 Hz`): `-2.2 dB` (remove chiado metálico de clipping)
     - `180–380 Hz` (`fade=80 Hz`): `+1.0 dB` (preserva calor/corpo natural da voz)
4. **Soft-Knee Safety Tamer + Soma com Headroom Limpo:** `tanh` suave acima de `0.38` + soma `0.94 * voz + 1.02 * banda`, seguida de normalização global para `-14.0 LUFS` e limitador True Peak transparente (`alimiter=limit=0.87096:attack=3:release=50:asc=1:level=0`, `-1.2 dBTP`).

