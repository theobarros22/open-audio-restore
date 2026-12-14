# IA de voz local: DeepFilterNet3

Estado em 14/12/2026. Escopo: motor (`oar/backends/`), CLI (`audio.py voice`), Studio (botão **Melhorar voz**) e instalador Windows.

## No Studio

Aba **Tratamento → Voz IA (local)**: campos **Limite (dB)** (padrão 12; `0` = sem limite) e **Mistura (%)** (padrão 100), botão **Melhorar voz**. Com uma seleção, trata só a seleção (com emenda suave de 10 ms nas bordas); sem seleção, o arquivo inteiro. Entra no histórico (desfazer/refazer), no projeto `.oar.json` e em **Depois**, **Resíduo**, regiões e exportação, que sai na profundidade original. Se o modelo ou o ONNX Runtime não estiverem disponíveis, o Studio avisa e não altera nada.

Ordem de processamento: as operações de voz rodam **primeiro**, sobre o original, e geram um estágio intermediário em cache na profundidade da fonte (reaproveitado entre prévia, regiões e exportação). Redução por perfil e máscaras espectrais são aplicadas depois, sobre esse estágio. O resíduo é sempre original − tratado. Consequência: um perfil de ruído aprendido no original fica um pouco "maior" que o ruído que sobrou depois da IA, ou seja, atenua mais, sempre limitado pelo seu dB. Várias operações de voz são calculadas a partir do original; onde se sobrepõem, a mais recente vale.

## O que é usado

| Item | Valor |
|---|---|
| Modelo | DeepFilterNet3, release oficial v0.5.6 (`models/DeepFilterNet3_onnx.tar.gz`) |
| Origem fixada | commit `978576aa8400552a4ce9730838c635aa30db5e61` de `Rikorose/DeepFilterNet` (mesmo arquivo no `HEAD` de nov/2026) |
| SHA-256 | `c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616` (7 983 136 bytes) |
| Licença dos pesos | MIT OR Apache-2.0. O README do upstream declara que código **e pesos** do repositório seguem a licença dupla. Usamos a opção MIT (`packaging/windows/DEEPFILTERNET-LICENSE.txt`). |
| Runtime | ONNX Runtime (MIT, Microsoft), CPU |
| Sem torch | O pipeline de features e filtro do DeepFilterNet foi portado para numpy (`oar/backends/deepfilternet.py`). |

O `.tar.gz` é lido em memória: só os membros regulares `enc.onnx`, `erb_dec.onnx`, `df_dec.onnx` e `config.ini` são aceitos, nada é extraído no disco, e o `config.ini` é conferido contra os parâmetros do port (48 kHz, FFT 960, hop 480, 32 ERB, 96 bins DF, ordem 5, lookahead 2). O aplicativo nunca baixa nada: `packaging/fetch_models.py` é ferramenta de build/dev e só move o arquivo para o lugar depois de conferir tamanho e SHA-256.

Ordem de busca do modelo: `OAR_MODELS_DIR`, `~/.open-audio-restore/models`, pasta `models` ao lado do executável instalado. Uma cópia que existe mas falha no SHA-256 gera erro (não cai silenciosamente para outra pasta).

## Pipeline

Reproduz o `enhance()` offline de referência (`df/enhance.py` + `libDF`): STFT com janela Vorbis, features ERB em dB com normalização exponencial (α = 0,99) e espectro complexo com normalização unitária nos 96 primeiros bins, deslocamento de 2 quadros de lookahead do encoder, máscara ERB nos bins altos, *deep filtering* complexo de ordem 5 nos 96 bins baixos, limite de atenuação opcional e ISTFT, com o atraso de `fft − hop` removido. Saída com exatamente o mesmo número de amostras.

Arquivos longos são processados em janelas de 15 s com 6 s de contexto à esquerda, 8 quadros à direita e *crossfade* espectral de 0,5 s. O estado de normalização é carregado exatamente entre janelas. O estado recorrente (GRU) não é exposto pelos grafos ONNX oficiais, então ele é reaquecido no contexto: essa é a única diferença para uma passada única.

No adaptador (`VoiceModelAdapter`):

- 16, 24 e 32 bits nativos; a saída sai na profundidade da fonte.
- Fonte fora de 48 kHz só é aceita com `allow_resample=True` (a CLI liga). A conversão é sinc com janela Kaiser (β = 9, 32 cruzamentos por zero, corte em 95 % do Nyquist menor), ida e volta.
- Estéreo: canais independentes (padrão) ou *downmix* explícito.
- `treated = mix × wet + (1 − mix) × dry`; `residual = dry − treated`.
- Memória limitada: saída do modelo vai para um arquivo temporário float32 por canal; o original só é lido e a impressão digital é conferida antes de publicar.
- Sem modelo ou sem ONNX Runtime: o adaptador cai para o DSP clássico (se permitido); a CLI falha com mensagem clara e não escreve nada.

## Validação

| Teste | Resultado |
|---|---|
| STFT → ISTFT | erro máx. 9e-8 (transparente) |
| Voz real + ruído real (amostras do repositório upstream, 10,6 s, uso só local) | SI-SDR 0 → 10,5 dB; 5 → 14,6 dB; 10 → 18,4 dB |
| Janelas de 15 s vs. passada única (voz real, 32 s) | SI-SDR igual (10,81 vs 10,80 dB); diferença global −42 dB; pior trecho de 100 ms −23,5 dB |
| Vogal sintética + ruído branco (testes automatizados) | ruído −37 dB no silêncio; correlação com a voz limpa 0,996 |
| Limite de 12 dB | redução do ruído entre 10 e 13 dB |
| 24 bits estéreo 44,1 kHz | taxa, canais, bits e duração preservados; `tratado + resíduo = original` até 2,5 LSB de 24 bits; original intacto (SHA-256) |

## Desempenho (Linux, Xeon 2,3 GHz, 4 núcleos, 300 s de áudio)

| Caso | RTF | Velocidade |
|---|---|---|
| 48 kHz mono 16 bits | 0,027 | ~37x tempo real |
| 48 kHz estéreo 24 bits | 0,054 | ~18x |
| 44,1 kHz estéreo 24 bits (com conversão) | 0,10 | ~10x |

Pico de RAM do processo CLI em 10 min de áudio: ~0,7 GB (48 kHz mono) a ~0,95 GB (44,1 kHz estéreo). Janelas de 30 s eram ~5 % mais rápidas mas chegavam a 1,05 GB, por isso o padrão é 15 s. Reproduza com `python -m benchmarks.voice_dfn3`.

## Impacto no instalador

| Item | Em disco | No instalador (LZMA2) |
|---|---|---|
| ONNX Runtime (`onnxruntime.dll` + `onnxruntime_pybind11_state.pyd`, wheel 1.23.2 win_amd64) | ~35 MB | ~7,2 MB |
| Modelo DeepFilterNet3 (já comprimido) | 8,0 MB | ~8,0 MB |
| **Total estimado** | **~+43 MB** | **~+15 MB** |

Estimado comprimindo os binários com LZMA no Linux; o número real só sai do build Windows.

## Riscos e pendências

1. **Não testado no Windows.** O `build.ps1` agora inclui ONNX Runtime e o modelo, mas o instalador não foi gerado nesta etapa. O ONNX Runtime depende do runtime do Visual C++ (`msvcp140.dll`); se ele faltar numa máquina limpa, a importação falha e o aplicativo cai para o DSP clássico. Validar em Windows 10/11 limpo.
2. **Studio testado só no Linux (Xvfb).** O fluxo completo (prévia, exportação 24 bits, projeto) tem teste automatizado, mas não foi usado à mão no Windows.
3. **Modelo de fala.** O DeepFilterNet3 foi treinado para voz falada; música, canto e efeitos tendem a ser tratados como ruído. Não é ferramenta para equilibrar voz e instrumentos (isso é o P5, stems).
4. **Reaquecimento do GRU.** A cada 15 s há uma emenda; medida como inaudível nos testes (SI-SDR igual), mas não foi feita escuta cega com gravações reais do usuário.
5. **Sem métrica perceptual.** SI-SDR e testes sintéticos não substituem PESQ/DNSMOS nem escuta crítica em gravações reais de 24 bits.
6. **DPDFNet2 continua placeholder** (SHA que não corresponde a nenhum arquivo): sempre reporta pesos ausentes.
