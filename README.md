# open-audio-restore

[English](README.en.md) · [Português](README.md) · [简体中文](README.zh-CN.md)

[Baixar o instalador do Studio para Windows x64](https://github.com/theobarros22/open-audio-restore/releases/download/v0.2.0-beta.2/OpenAudioRestore-0.2.0-beta.2-windows-x64-setup.exe) · [Guia de instalação e compilação](docs/windows-installation.md)

![Ilustração conceitual do open-audio-restore e suas ferramentas de áudio](docs/assets/open-audio-restore.webp)

*Ilustração conceitual: a interface, os exemplos de código e a expressão “zero latency” na imagem não descrevem necessariamente o comportamento atual do aplicativo.*

Artigo sobre captação multicâmera com microfones Hollyland: [Português](docs/gravacao-multicamera-hollyland.md) · [English](docs/recording-multicamera-hollyland.en.md) · [简体中文](docs/recording-multicamera-hollyland.zh-CN.md).

**Capabilities / Capacidades / 功能说明** · [English](docs/capabilities.en.md) · [Português](docs/capabilities.pt-BR.md) · [简体中文](docs/capabilities.zh-CN.md) · [Como colaborar](CONTRIBUTING.md)

Um restaurador de áudio **local, gratuito, código aberto e não destrutivo para Windows**, focado em recuperar clareza de voz, editar regiões no espectrograma, corrigir gravações problemáticas e equilibrar voz e instrumentos — tudo rodando no seu próprio computador, sem nuvem, sem upload e sem sobrescrever o arquivo original.

---

## Instale e conheça o Studio

[Veja as ferramentas em português, inglês e chinês](docs/ferramentas-studio-trilingue.md) · [Comparação visual com Open Capture](docs/open-capture.md)

[**Baixar instalador Windows x64 — 0.2.0 beta 2**](https://github.com/theobarros22/open-audio-restore/releases/download/v0.2.0-beta.2/OpenAudioRestore-0.2.0-beta.2-windows-x64-setup.exe) · [Notas e verificação SHA-256](https://github.com/theobarros22/open-audio-restore/releases/tag/v0.2.0-beta.2)

Execute o instalador e abra **Open Audio Restore** no menu Iniciar. O pacote inclui Python. O instalador foi testado na máquina de desenvolvimento e em uma máquina virtual Windows Server 2022 hospedada pelo GitHub. O instalador não possui assinatura digital. [Guia de instalação](docs/windows-installation.md#instalar).

![Studio instalado com visão geral, espectrograma e painel de tratamento em português](docs/assets/studio-current-pt-BR.png)

O Studio instalado com áudio sintético mostra o espectrograma e os controles de redução de ruído e máscara espectral. O botão **Exportar MP4** fica ao lado do seletor de idioma.

[Abrir a tela de resultado da exportação MP4](docs/assets/studio-mp4-export.png). A amostra preservou os 75 quadros e exibiu 0 ms de desvio detectado.

*Studio em português com um WAV sintético estéreo aberto. A visão geral fica acima do espectrograma e o painel de tratamento aparece à direita.*

- **Visão geral, espectrograma e waveform** ajudam a localizar trechos e navegar pelo áudio com zoom e pan.
- **Seleção e tratamento** permitem escolher um trecho, reduzir ruído por perfil e aplicar uma máscara espectral por faixa de frequência.
- **Regiões e marcadores** organizam pontos e trechos do projeto. Os controles de escuta permitem comparar o áudio original, o resultado e o resíduo.
- **Projetos e histórico** permitem salvar e reabrir projetos, desfazer ou refazer edições e exportar para um novo WAV.
- **Idioma** alterna os menus entre português, inglês e chinês simplificado.

![Studio instalado exibindo os menus em inglês](docs/assets/studio-current-en.png)

*Interface em inglês com o mesmo arquivo de teste.*

![Studio instalado exibindo os menus em chinês simplificado](docs/assets/studio-current-zh-CN.png)

*Interface em chinês simplificado com o mesmo arquivo de teste.*

## Nossa intenção e o que estamos construindo

Gravações reais quase sempre chegam com problemas difíceis: ruído de fundo constante, zumbidos em frequências específicas, **voz muito alta e estourando (*clipping*) enquanto os instrumentos ficam baixos**, ou canais estéreo que precisam ser tratados separadamente.

Nossa intenção com o **open-audio-restore** é construir uma ferramenta transparente, auditável e colaborativa — com base em Python puro e extensões opcionais de IA local (ONNX Runtime CPU) — onde cada etapa do áudio possa ser **ouvida, medida e comparada** (incluindo ouvir exatamente o resíduo que foi removido).

### Prioridades do produto
1. **Restaurar diálogo e voz:** redução por perfil espectral por canal, edição de regiões tempo-frequência com bordas suaves, escuta do resíduo (`original − tratado`), controle de intensidade e IA local opcional com fallback clássico offline.
2. **Equilibrar voz e música (2 stems):** separar voz musical e acompanhamento em faixas alinhadas para tratar voz estourada (*de-clipping*/limpeza) e ajustar o volume relativo entre voz e instrumentos de forma agradável.
3. **Integridade e privacidade:** processamento 100% local, zero downloads implícitos, escrita atômica sem sobrescrever arquivos e projetos `.oar.json` não destrutivos.

---

## O que já está pronto hoje

Todo o motor central vive em `oar/` em **Python 3 + NumPy** (única dependência obrigatória; o instalador Windows já inclui):

- **Leitura WAV PCM16/24/32 por blocos e `split` bit-exato (`oar/audio_io.py`, `oar/timeline.py`):** leitura limitada por bloco com detecção de truncamento, suporte a espaços/Unicode e separação L/R em passagem única com publicação atômica sem sobrescrita.
- **Espectrograma e Waveform navegáveis (`oar/spectral.py`, `oar/waveform.py`):**
  - FFT real empacotada em Python puro com grade globalmente ancorada, cache LRU por canal com invalidação automática por fingerprint e troca de paleta sem recomputar FFT.
  - Visão geral min/max por canal com preservação de impulso de 1 amostra, antífase por canal, zoom na seleção, clique para navegar e zoom vertical apenas de exibição.
  - **Benchmark validado em WAV estéreo de 60 min (48 kHz, 659 MiB):** abertura fria em **1,09 s**, zoom em cache p95 em **61,8 ms** e pico de RAM em **11,9 MiB**.
- **Restauração por perfil, máscara espectral e resíduo (`oar/profile.py`, `oar/render.py`):**
  - Perfil de ruído versionado por canal, máscara retangular tempo-frequência com bordas cossenoides suaves, reconstrução overlap-add com erro unitário `< 1e-5`, exportação alinhada de `tratado` e `resíduo` (`original − tratado`) e cancelamento cooperativo.
- **Projetos `.oar.json`, Regiões e Desfazer/Refazer (`oar/project.py`, `oar/history.py`):**
  - Salvamento transacional, marcadores e regiões persistentes (mesmo `SampleSpan` para seleção, escuta e exportação), migração de projetos legados, histórico não destrutivo (`EditHistory`) e rejeição de caminhos de exportação embutidos no projeto.
- **Fundação de IA local offline e Benchmarks (`oar/jobs.py`, `oar/models.py`, `oar/backends/voice.py`, `benchmarks/`):**
  - Controlador de jobs em segundo plano, manifesto de modelo com verificação offline de SHA-256, adaptador de fala com compensação de atraso, proteção contra `NaN`/`Inf`, mistura dry/wet, modos estéreo explícitos e fallback clássico offline + harness de benchmark repetível por semente.

---

## Como usar

Para executar a partir do código-fonte, use **Python 3.12+** na raiz do repositório. O comando `audio.py spectrum` usa FFmpeg. A exportação MP4 usa `ffmpeg` e `ffprobe` no `PATH`.

### Interface Windows (Studio)

Use **Idioma**, no cabeçalho, para alternar entre **Português**, **English** e **简体中文**. Veja a nova bancada de edição no [guia visual do Studio](DESIGN.md).

![Studio instalado em português](docs/assets/studio-current-pt-BR.png)

Abra **Abrir Studio.cmd** ou execute:

```powershell
python studio.py
```

No Studio você pode:
- Abrir áudio mono ou estéreo e navegar pela **visão geral min/max** e pelo detalhe em **Espectrograma** ou **Waveform**.
  - WAV PCM16, PCM24 e PCM32 abrem direto, sem FFmpeg, e são **editados e exportados na mesma profundidade** do original. WAV float, FLAC, MP3, M4A/AAC, Ogg/Opus e AIFF precisam de `ffmpeg` e `ffprobe` no `PATH`.
  - Esses formatos viram uma **cópia de trabalho PCM 24 bits** em `%USERPROFILE%\.open-audio-restore\conformed`, reaproveitada pelo SHA-256 do arquivo. O original nunca é alterado. Se o áudio decodificado passar de 0 dBFS, ele é atenuado para −0,1 dBFS e o Studio avisa o ganho aplicado.
  - As prévias de escuta (antes/depois/resíduo) tocam em 16 bits; a exportação usa a profundidade do arquivo de trabalho.
- Usar **Zoom + / Zoom - / Zoom seleção / Ver tudo**, arrastar no gráfico para selecionar um trecho em frames inteiros e gerenciar **Regiões** (criar, selecionar, renomear, excluir, ouvir e exportar).
- Aplicar **Reduzir ruído** (por perfil) ou **Aplicar máscara** (banda de frequência + ganho em dB), cancelar processamentos longos e comparar **Ouvir antes**, **Ouvir depois** e **Ouvir resíduo**.
- Usar **Desfazer / Refazer** (`Ctrl+Z` / `Ctrl+Y`), **Salvar/Abrir projeto (`.oar.json`)** e **Salvar WAV** sem sobrescrever o original.

**Exportar MP4** recebe um vídeo MP4 e um WAV PCM16 ou PCM24, mono ou estéreo, já alinhado e com a duração do vídeo inteiro. Pode ser usado sem abrir um projeto. O Studio preserva os pacotes e a temporização da imagem, codifica AAC a 48 kHz e mede o pico após decodificar o AAC. Se precisar, aplica correções pontuais ou ajuste de ganho e mede novamente para respeitar −1 dBTP. O Studio confere se o AAC medido e os pacotes de imagem chegaram intactos ao MP4 e mostra o desvio detectado contra o WAV. Se houver áudio no vídeo base, o Studio também compara essa referência ao WAV e recusa desalinhamento ou evidência insuficiente. Sem referência, a conferência mede apenas WAV → MP4. O export não ajusta a sincronia nem inspeciona movimentos labiais. Use **Cancelar** ou `Esc` durante o processamento.

### Linha de comando (CLI)

```powershell
python audio.py split entrada.wav canais
python audio.py spectrum entrada.wav espectrogramas
python audio.py denoise entrada.wav limpa.wav --profile-start 0.1 --profile-end 0.8 --db 12
python audio.py denoise entrada.wav limpa.wav --profile-start 0.1 --profile-end 0.8 --db 12 --residual residuo.wav
python audio.py voice entrada.wav voz.wav --limit-db 12 --residual residuo.wav
```

**IA de voz local (`voice` e botão *Melhorar voz* no Studio).** Usa o DeepFilterNet3 (v0.5.6, pesos MIT/Apache-2.0) em ONNX Runtime na CPU, sem rede e sem *upload*, e não precisa de perfil de ruído. Mantém a profundidade original (16/24/32 bits) e a taxa original: fontes fora de 48 kHz são convertidas com um filtro sinc de banda limitada só para o modelo e voltam à taxa original. `--limit-db` limita a atenuação do ruído (padrão 12 dB, `0` = sem limite) e `--mix` mistura o sinal tratado com o original. O resíduo é original − tratado (soma confere até 1 LSB de quantização). Pelo código-fonte, instale `pip install onnxruntime` e baixe o modelo fixado por SHA-256 com `python packaging/fetch_models.py` (vai para `~/.open-audio-restore/models`); o instalador Windows já traz os dois. Medido em CPU Xeon de 4 núcleos (Linux): RTF 0,027 em 48 kHz mono (~37x tempo real), 0,054 em estéreo 24 bits e 0,10 em 44,1 kHz estéreo (com conversão de taxa); pico de ~0,7–0,95 GB de RAM. Detalhes e limites em [docs/ia-de-voz-deepfilternet3.md](docs/ia-de-voz-deepfilternet3.md).

### Testes e benchmark

```powershell
python -m unittest discover -s tests -v
python test_audio.py
python -m benchmarks.run --out test-output/bench-local
python -m benchmarks.voice_dfn3 --seconds 120
```

---

## Roadmap aberto (como vamos evoluir)

| Marco | Escopo | Status |
|---|---|---|
| **P0** | Baseline reproduzível, fixtures por semente e harness JSON | Concluído (`benchmarks/`) |
| **P1** | Leitura por blocos, `split` bit-exato, espectrograma + visão geral min/max navegável | Concluído |
| **P2** | Perfil por canal, máscara tempo-frequência, resíduo, projetos `.oar.json`, regiões e undo/redo | Concluído |
| **P3** | IA local para fala (manifesto SHA-256, adaptador, fallback clássico) com DeepFilterNet3 real | DeepFilterNet3 funcionando no motor, na CLI e no Studio (*Melhorar voz*) · teste manual no Windows com gravações reais em aberto · DPDFNet2 não avaliado |
| **P4** | Build Windows, CI, avisos de terceiros e release beta | Beta publicada; teste automatizado em Windows Server 2022 concluído |
| **P5** | Separação voz musical + acompanhamento (2 stems), *de-clipping* de voz estourada e remix equilibrado | Próximo foco prático |

O plano completo de engenharia está documentado em [docs/superpowers/plans/2026-12-07-open-audio-restore.md](docs/superpowers/plans/2026-12-07-open-audio-restore.md).

---

## Quer colaborar com a gente?

Procuramos colaboradores interessados em áudio, DSP, IA local e ferramentas abertas — seja com código, benchmarks, testes de escuta ou empacotamento Windows.

Veja o guia completo em **[CONTRIBUTING.md](CONTRIBUTING.md)** com a arquitetura dos módulos, áreas abertas (como *de-clipping*, separação em 2 stems e modelos ONNX CPU) e regras de privacidade e qualidade.

---

## Licença

MIT. Preserve o aviso de copyright e a licença ao redistribuir o código.
