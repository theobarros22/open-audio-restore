# Arquitetura e colaboração

Este guia explica como contribuir para o open-audio-restore. O produto é um aplicativo local para restauração de áudio, com edição não destrutiva e preservação dos canais. O [plano consolidado](superpowers/plans/2026-12-08-arquitetura-seguranca-orquestracao.md) é a referência para contratos, segurança e critérios de aceite; o [plano de implementação](superpowers/plans/2026-12-07-open-audio-restore.md) contém a evolução por marcos.

## Arquitetura

```mermaid
flowchart LR
    UI[Studio e CLI] --> R[Pedido validado]
    P[Projeto e revisão] --> R
    F[WAV original] --> IO[Leitura por blocos]
    IO --> C[Cache por canal]
    C --> UI
    R --> J[Controle de job]
    IO --> W[Motor DSP e modelo opcional]
    J --> W
    W --> T[Temporários do job]
    T --> V[Validar fonte, saída e cancelamento]
    V --> O[Prévia ou exportação]
    O --> UI
```

`oar/timeline.py` e `oar/audio_io.py` definem intervalos e leitura; `oar/waveform.py` e `oar/spectral.py` servem visualizações; `oar/profile.py` e `oar/render.py` processam áudio; `oar/project.py` e `oar/history.py` mantêm o projeto e as revisões. CLI e Studio compartilham o motor. O WAV original é preservado; o cache é descartável.

## Fluxo de contribuição e revisão

```mermaid
flowchart TD
    A[Conferir estado e dono dos arquivos] --> B[Reproduzir comportamento ou falha]
    B --> C[Alteração pequena e teste específico]
    C --> D[Primeira revisão por outro agente]
    D -->|Achado| C
    D -->|Aprovada| E[Testes integrados e segurança]
    E -->|Regressão| C
    E -->|Aprovada| F[Registrar commit, comandos e limites]
    F --> G[Aceite do integrador]
```

Um único agente edita cada arquivo durante uma integração. Mudanças de contrato são aceitas antes de seus consumidores. O revisor registra arquivo, linha, reprodução, impacto e correção esperada; o autor não aprova a própria entrega. Commits devem cobrir mudanças verificáveis e não incluir dados privados ou alterações alheias.

## Dependências dos gates

```mermaid
flowchart LR
    G0[G0 Inventário e LRU] --> G1[G1 Segurança e publicação]
    G1 --> G2[G2 Escala do motor clássico]
    G2 --> G4[G4 Beta clássico]
    G1 --> G3[G3 IA real e avaliação]
    G2 --> G3
    G3 --> G5[G5 Dois stems utilizáveis]
```

Pesquisa de modelos, fixtures de segurança e preparação de build podem ocorrer em paralelo. A entrega de IA exige artefatos verificáveis, contratos estabilizados e avaliação própria. O beta clássico pode avançar sem modelos ainda não aprovados. Cada gate falho bloqueia as entregas dependentes até correção e nova verificação.

## Verificação local

Na raiz do projeto, com Python e FFmpeg conforme o README:

```powershell
python -m unittest discover -s tests -v
python test_audio.py
python -m benchmarks.run --out test-output/bench-local
```

Quando o ambiente exigir o proxy RTK, prefixe cada comando com `rtk proxy`. Guarde evidências sintéticas e logs em `test-output/`; não inclua gravações privadas, transcrições, segredos ou caminhos pessoais em commits e relatórios compartilhados.

## Evidências e limites

A validação de integração registrada anteriormente está em [continuation-validation.md](continuation-validation.md), e os experimentos de áudio estão no [diário](experiments-log.md). A suíte então passou com 108 testes, antes da última alteração candidata na LRU de bordas; essa contagem não comprova o estado posterior. O benchmark atualizado de 60 minutos ainda precisa de conclusão e relatório reproduzível.

Os manifestos experimentais de modelos precisam de origem, licença e hashes reais verificados antes de habilitar inferência. O ensaio musical v3 registrou vazamento vocal perceptível; métricas isoladas e contagem de testes não aprovam qualidade auditiva. Confira sempre a branch, o HEAD e as alterações presentes antes de executar trabalho novo.
