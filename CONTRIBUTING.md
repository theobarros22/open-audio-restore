# Contribuindo com o open-audio-restore

Obrigado pelo interesse em ajudar a construir o **open-audio-restore**! Este projeto nasceu para ser um restaurador de áudio **local, aberto, reproduzível e acessível para Windows** — capaz de limpar gravações de voz, editar regiões do espectrograma, corrigir voz estourada (*clipping*) e equilibrar voz e instrumentos sem depender de nuvem ou assinaturas.

---

## Como o projeto está organizado

Todo o núcleo vive no pacote `oar/` em **Python 3 (biblioteca padrão)**, compartilhado entre a CLI (`audio.py`) e a interface desktop (`studio.py`):

| Módulo | Responsabilidade |
|---|---|
| `oar/audio_io.py` | Leitura de WAV PCM16 por blocos limitados (`probe`, `read_blocks`) e `split_wav` bit-exato com publicação atômica sem sobrescrita. |
| `oar/timeline.py` | Coordenadas canônicas em frames (`SampleSpan`), bandas de frequência com limite de Nyquist (`FrequencyBand`), `AudioInfo`, `Marker` e `Region`. |
| `oar/spectral.py` | Motor STFT em Python puro (FFT real empacotada), níveis de resolução, cache LRU por canal com invalidação por fingerprint e renderizador PPM independente de paleta. |
| `oar/waveform.py` | Agregação min/max por blocos com preservação de impulso de 1 amostra, antífase por canal, cache LRU e renderizador PPM com zoom vertical só de exibição. |
| `oar/profile.py` | Aprendizado e validação de perfil espectral de ruído por canal (`NoiseProfile`). |
| `oar/render.py` | Cadeia unificada de renderização não destrutiva (`ProfileDenoiseOp`, `SpectralGainOp`), overlap-add ancorado na grade global, resíduo alinhado (`original - tratado`), cancelamento cooperativo e `write_wav_atomic`. |
| `oar/project.py` | Persistência transacional de projetos `.oar.json` (seleções, perfis, operações, marcadores, regiões) sem embutir caminhos de exportação. |
| `oar/history.py` | Histórico não destrutivo (`EditHistory`) com `revision_id` monotônico para `Desfazer`/`Refazer` e descarte de renders obsoletos. |
| `oar/jobs.py` | Controlador de jobs em segundo plano (um worker por vez, progresso e cancelamento cooperativo). |
| `oar/models.py` | Manifesto versionado de modelos locais (`ModelManifest`) com verificação offline de tamanho e SHA-256 (zero downloads implícitos). |
| `oar/backends/voice.py` | Adaptador opcional de IA local para fala com compensação de atraso, proteção contra `NaN`/`Inf`, mistura dry/wet, modos estéreo explícitos e fallback clássico. |
| `benchmarks/` | Fixtures sintéticas por semente (`fixtures.py`) e harness repetível em JSON (`run.py`). |
| `audio.py` | CLI (`split`, `spectrum`, `denoise` com `--residual`). |
| `studio.py` | Interface Windows em Tkinter (visão geral min/max, espectrograma/waveform, zoom/pan, regiões, A/B + resíduo, desfazer/refazer e projetos). |

---

## Ambiente e testes locais

Não é necessário instalar dependências externas para rodar o núcleo e a suíte de testes (apenas **Python 3.12+** e, para `audio.py spectrum`, o **FFmpeg** no `PATH`).

Na raiz do repositório:

```powershell
# Suíte completa de testes unitários e de integração
python -m unittest discover -s tests -v

# Suíte de regressão ponta a ponta da CLI
python test_audio.py

# Benchmark sintético determinístico (salva relatório em test-output/)
python -m benchmarks.run --out test-output/bench-local

# Abrir a interface desktop no Windows
python studio.py
```

---

## Onde precisamos de colaboradores agora

Você pode ajudar em qualquer uma destas frentes:

1. **Restauração de voz estourada (*de-clipping*) e nivelamento dinâmico:** algoritmos de reconstrução de picos clipados e controle suave de dinâmica sem artefatos metálicos.
2. **Separação de voz e acompanhamento (2 stems — P5):** integração e validação local de modelos abertos (ex.: MDX-Net / ONNX Runtime CPU) com compensação de atraso, licença verificada e remixagem equilibrada entre vocal e instrumentos.
3. **Modelos locais de fala (P3):** validação comparativa de DeepFilterNet / DPDFNet2 em CPU com corpus autorizado, preservando consoantes e fallback clássico offline.
4. **Formatos adicionais (P1+):** suporte a WAV PCM24, float32 e FLAC mantendo o contrato de leitura por blocos.
5. **Interface e acessibilidade (`studio.py`):** atalhos de teclado, prévia em loop de região, inspeção visual de marcadores e polimento da experiência no Windows.
6. **Empacotamento Windows e CI (P4):** build portátil em Windows limpo, checksums e GitHub Actions com fixtures sintéticas.

---

## Regras de qualidade e privacidade

- **Nunca commite mídia privada ou protegida por direitos autorais.** Use `test-output/` (ignorado pelo `.gitignore`) para testes com áudios reais e compartilhe apenas fixtures sintéticas geradas por código ou amostras com autorização explícita.
- **Nunca sobrescreva o WAV original** e nunca publique arquivos parciais em caso de erro ou cancelamento (use publicação atômica sem sobrescrita).
- **Zero downloads implícitos:** pesos de modelos opcionais devem ser verificados por SHA-256 e baixados somente com ação explícita do usuário.
- **Mantenha cada PR/commit focado e verificável**, com testes cobrindo o comportamento novo e toda a suíte passando (`unittest` + `test_audio.py`).
