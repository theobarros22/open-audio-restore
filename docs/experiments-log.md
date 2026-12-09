# Diário de Experimentos e Aprendizados de Engenharia — open-audio-restore

Este documento registra aprendizados reais, acertos, erros evitados e decisões técnicas colhidos durante os testes do motor `open-audio-restore` em gravações reais e sintéticas. **Nenhum arquivo de áudio privado ou caminho pessoal é incluído aqui** — apenas métricas técnicas, diagnósticos e melhorias planejadas para o motor.

---

## Experimento 01 — Gravação ao vivo de mesa com voz estourada e banda baixa

### Cenário
- Gravação longa (`~75,7 min`, WAV PCM16 estéreo `44,1 kHz`, `801 MB`) captada em gravador portátil a partir de mesa de som ao vivo.
- Queixa perceptiva: **voz muito alta e estourando (*clipping*)**, **instrumentos quase inaudíveis** (parecendo alguém cantando sozinho, sem sensação de banda).

### Diagnóstico técnico automático (leitura por blocos)
- **Correlação L/R:** `-0.9991` (**antífase quase perfeita**).
  - *Causa provável:* saída mono balanceada da mesa ligada a uma entrada estéreo desbalanceada do gravador (`L = +sinal`, `R = -sinal`).
  - *Impacto:* em celulares, caixas mono e redes sociais que somam `L + R`, o sinal praticamente se cancela.
  - *Achado extra:* o canal R entrou `0,38 dB` abaixo do L (`-9,08 dBFS` vs `-8,70 dBFS`), acumulando **1,67 milhão de amostras clipadas a menos** (`9,59 M` vs `11,26 M`).
- **Clipping severo:** ~`531 mil` eventos de saturação no show, com RMS chegando a `-5,2 dBFS` nos trechos mais fortes.

### Erros evitados e acertos

| Iteração | O que foi feito | Resultado medido / percebido | Aprendizado para o motor `oar` |
|---|---|---|---|
| **v1 (erro detectado)** | Redução de ganho (`-6 dB`) aplicada **antes** do `adeclip`. | Reduziu clipping parcialmente (`136.354 → 498` amostras em 30s), mas os *flat-tops* desceram de `0 dBFS` para `-6 dBFS`, impedindo o detector de enxergar todos os picos achatados. | **Regra de pipeline:** *de-clipping* deve sempre rodar em `float32` sobre o sinal em escala cheia **antes** de qualquer atenuação; o headroom (`-3` a `-4 dB`) e o limitador entram **depois** para acomodar os picos reconstruídos. |
| **v2 (acerto)** | Seleção do canal menos clipado com inversão de polaridade (`-R`) → `adeclip` em `float32` → `-4 dB` headroom → EQ suave + compressão + limitador `-1 dB`. | Clipping caiu de `136.354 → 44` (**-99,97%**) no trecho 1 e `128.164 → 47` (**-99,96%**) no trecho 2. **Avaliação auditiva:** limpeza do estouro aprovada ("ficou muito boa"), porém EQ sozinho não trouxe a banda para acompanhar a voz. | 1) Adicionar **detector automático de antífase** e seleção/reconstrução inteligente do canal menos clipado no motor `oar`.<br>2) Para equilibrar voz dominante vs. banda baixa em gravação mixada, é indispensável **separação em 2 stems (P5: vocal + acompanhamento)** antes de equalizar e remixar. |
| **Ambiente `uv` (infra)** | Criação de `venv` com pacotes grandes (`torch`/`scipy`) em unidade diferente do cache `uv` (`C:` → `J:`). | `uv` não pôde usar hardlink entre discos diferentes e fez cópia lenta arquivo-a-arquivo; ao mover para o mesmo volume do cache (`C:`), os 59 pacotes instalaram em **7,53 s**. | Documentar na instalação opcional de IA (P3/P5) o uso de `venv` no mesmo volume do cache `uv` (ou build ONNX leve sem PyTorch). |
| **Dependência `audio-separator` (bug upstream)** | `audio-separator 0.49.1` falhou ao importar `audioread` (`ModuleNotFoundError`) mesmo com `[cpu]`. | Resolvido imediatamente instalando `audioread==3.1.0` no ambiente isolado. | Fixar `audioread` explicitamente no manifest/lock do backend opcional P5. |
| **v3 — Separação em 2 stems (`UVR-MDX-NET-Inst_HQ_3.onnx`)** | Separação sobre o áudio já corrigido de fase e de-clippado (`float32`), em CPU (`onnxruntime 1.32.0`). | Tempo: **20–25 s** para cada trecho de 30 s em CPU.<br>**Medição real do desbalanceamento:**<br>• Trecho 1: Voz `-10,21 dBFS` vs. Banda `-27,87 dBFS` (**banda 17,66 dB abaixo da voz**).<br>• Trecho 2: Voz `-9,95 dBFS` vs. Banda `-24,63 dBFS` (**banda 14,68 dB abaixo da voz**). | Com os 2 stems isolados, é possível trazer a banda para perto da voz (`+9` a `+11 dB` + compressão de cola + EQ de corpo/brilho + leve abertura estéreo só nos instrumentos) mantendo a voz limpa e centrada (`-5` a `-6 dB` + HPF `95 Hz` + suavização de `3,2 kHz`), gerando a sensação real de banda ao vivo. |

| **Limitador (`alimiter`) — erro evitado** | `alimiter=limit=-1dB` sem `level=false` aplicou auto-makeup e recolocou `730` a `10.886` amostras em `0 dBFS`. | Com `alimiter=limit=0.89:level=false:attack=5:release=60`, todas as 6 mixagens `v3` atingiram pico exato de **`-1,01 dBFS`** e **`0` amostras clipadas**. | Sempre desativar auto-makeup (`level=false`) e validar `clipped_samples == 0` após a etapa final de masterização/exportação. |

### Variações `v3` em avaliação auditiva (todas com pico `-1,01 dBFS` e `0` clips)
- **v3a (`banda_equilibrada`):** voz `-5 dB` + banda `+9 dB` com EQ de corpo (`100 Hz`), recorte complementar na região vocal (`2,5 kHz -1,5 dB`) e compressão suave.
- **v3b (`banda_cheia`):** voz `-6 dB` + banda `+11 dB` com mais corpo/cola dinâmica para instrumentos bem presentes.
- **v3c (`banda_palco_estereo`):** mesmo equilíbrio do `v3b`, mantendo a voz firme no centro e aplicando abertura estéreo discreta (`11 ms` + EQ complementar + ambiência curta) apenas na banda para simular palco ao vivo.
- **Avaliação auditiva (`v3`):** **reprovada** — o modelo `UVR-MDX-NET-Inst_HQ_3.onnx` deixou vazamento vocal no instrumental com `-17,66 dB` de diferença; ao amplificar `+9` a `+11 dB` na banda, o vazamento vocal distorcido subiu junto.

### Iteração `v4` — Separação em 2 trilhas independentes com BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`)
- **Estratégia:** separar com modelo de maior isolamento vocal (**BS-RoFormer**, SDR `12,98 dB`), tratar **Trilha 1 (Só Voz limpa)** e **Trilha 2 (Só Banda sem voz)** de forma totalmente independente (permitindo audição isolada de cada trilha antes de mixar) e somar uma **Trilha 3 (Mix natural)** sem efeitos artificiais.
- **Desempenho medido em CPU (30 s, 44,1 kHz):** `~6 min` (`28,8 s`/bloco × 12 blocos) vs. `20 s` no MDX-Net — trade-off importante para o motor P5 (suporte futuro a GPU/DirectML/CUDA reduz esse tempo em ~15–20x).
- **Saídas geradas (todas com `0` amostras clipadas):**
  - Stem bruto BS-RoFormer: Voz `-10,14 dBFS` vs. Banda `-27,65 dBFS` (`17,51 dB` de diferença).
  - Trilha 1 (Só Voz limpa): pico `-3,23 dBFS`, RMS `-15,85 dBFS`, `0` clips.
  - Trilha 2 (Só Banda limpa): pico `-1,01 dBFS`, RMS `-10,86 dBFS`, `0` clips.
  - Trilha 3 (Mix natural): pico `-1,01 dBFS`, RMS `-10,56 dBFS`, `0` clips.

## Live concert restoration / Restauração de show / 现场演出修复

[Field notes and measurements](live-show-restoration.md) for source alignment, vocal restoration, four-stem mixing and PCM24 mastering.
