# open-audio-restore — plano de implementação e arquitetura

> **Para quem executar:** use a skill executing-plans para avançar tarefa por tarefa. As caixas de seleção registram a execução. Cada tarefa começa com uma falha reproduzível ou uma medição da versão anterior e termina com uma verificação e um commit localizado.

**Objetivo.** Entregar um restaurador de áudio local para Windows que limpe gravações de voz, permita editar regiões do espectrograma, preserve canais e gere resultados comparáveis e reproduzíveis. Em um marco posterior, separar voz musical e acompanhamento como faixas exportáveis.

**Arquitetura.** O aplicativo desktop e a CLI compartilham a mesma cadeia de processamento por blocos. Edição, roteamento, redução por perfil e inferência opcional são operações declaradas em um projeto não destrutivo. Prévia, medição e exportação usam o mesmo plano de renderização.

**Stack proposta.** Python x64 e Tkinter para evoluir o produto existente. FFmpeg/ffprobe para formatos que o leitor WAV não cobre, com builds identificados. NumPy para FFT vetorizada depois de validar equivalência e ganho. ONNX Runtime CPU como candidato para inferência opcional, sujeito à compatibilidade dos modelos. Só estudar um núcleo nativo se o benchmark localizar um gargalo que essas opções não resolvam.

**Projeto.** [Repositório](https://github.com/theobarros22/open-audio-restore) · J:/PROJETOS/open-audio-restore · base verificada na main: 01110acf27b343bd622e46d69bf8e0323db33b5b.

> **Continuação em andamento:** o split por blocos e o zoom inicial já foram encontrados na branch de trabalho. Antes de retomar, leia a [seção 6](#6-complemento-wavepad--linha-do-tempo-regiões-e-histórico) e o [handoff revisado](2026-12-07-open-audio-restore-handoff.md).

## 1. Ponto de partida e fronteiras do produto

A CLI já tem spectrum, split e denoise. O Studio abre WAV PCM de 16 bits, exibe PNGs por canal, seleciona perfil e ouve antes/depois como arquivos inteiros. O filtro atual usa FFT de 2.048, Hann, salto de 512, suavização da máscara e reconstrução com sobreposição. A redução atual carrega os WAVs em memória. As operações aceitam mono e estéreo e a divisão L/R preserva as amostras. A suíte test_audio.py passou na revisão de base durante a elaboração deste plano, incluindo rejeição de entradas inválidas.

A medição existente usa 12 s de uma gravação de voz com interferência adicionada para teste controlado. O ajuste publicado mediu 10,54 dB de redução no intervalo de ruído e +2,50 dB de SI-SDR sobre a mistura de entrada. O filtro anterior mediu 11,13 dB de redução e SI-SDR praticamente igual ao atual. Essa medição é um caso de regressão, com uma referência que já podia conter ruído. A naturalidade e a generalização precisam de um ensaio com ouvintes e mais gravações.

| Evidência | Prioridade de implementação |
|---|---|
| Audacity 3.7.5 confirma cache por canal, estatística espectral e ataque antecipado por fila. | Cache da região visível e variante experimental do filtro de perfil. |
| ocenaudio 3.22.3 confirma chamadas de PSD em código de máquina e metadados do perfil por canal. A build também documenta DPDFNet2 e processamento por ONNX. | Perfil persistente com contrato espectral e adaptador de fala validado localmente. |
| Scripts do REAPER mostram matriz por amostra, máscara desenhada e reconstrução por FFT. | Roteamento explícito, máscara tempo-frequência, transições suaves e prévia alinhada. |
| Moises documenta trabalho assíncrono e stems exportáveis. Moises-Light detalha uma arquitetura de pesquisa em sub-bandas. | Jobs locais com progresso e dois stems primeiro. Comparar considerando o modo comercial realmente usado no ensaio. |

As prioridades serão **Restaurar diálogo** e **Separar voz de música**. O primeiro fluxo inclui redução por perfil, escuta do que foi removido, controle de intensidade, edição espectral e análise por canal. O segundo começa com vocal e acompanhamento. Reverb, clipping, falantes sobrepostos, quatro stems, plugins e captura ao vivo são problemas posteriores, com critérios próprios. Processamento e dados ficam locais no primeiro produto.

Evidências de referência, mantidas na unidade J:
- Investigação Audacity, ocenaudio e REAPER (test-output/other-audio-engines/INVESTIGACAO-COMPARATIVA.md)
- Investigação Moises (test-output/moises-static/INVESTIGACAO-MOISES.md)
- Medição de fala já realizada (test-output/voz-real/metrics.json)

## 2. Arquitetura e engenharia do processamento

~~~mermaid
flowchart LR
    A[WAV original] --> B[Leitor por blocos]
    P[Projeto: regiões, perfil e operações] --> C[Plano de render]
    UI[Studio e CLI] --> C
    B --> C
    B --> T[Cache de espectrograma por canal]
    T --> UI
    C --> D[Operadores DSP]
    C --> M[Adaptador de modelo opcional]
    D --> E[Saída alinhada]
    M --> E
    E --> F[Prévia e resíduo]
    E --> G[Exportação WAV]
    E --> H[Medições e histórico]
~~~

### 2.1 Dados, sessões e formatos

- Coordenada interna: intervalo de amostras [início, fim), inteiro, na taxa do arquivo. A interface mostra segundos e converte uma vez para amostras. A seleção em frequência usa Hz, com topo limitado à frequência de Nyquist. Canal é índice da entrada e mantém o mapa L/R.
- Buffer de processamento: float32, arranjo planar [canal, amostra], amplitude de PCM inteiro mapeada para escala normalizada. Uma cópia L/R sem processamento conserva o PCM original exatamente, incluindo a taxa e a contagem. Na saída tratada, medir amostras fora da faixa e definir conversão explícita. Quantizar só na saída com dither opcional quando reduzir resolução. A primeira versão mantém WAV PCM16 como padrão. PCM24 e float32 entram depois de validar leitor e escrita.
- Entrada e saída: WAV direto para PCM16, mono/estéreo. O próximo leitor cobre PCM24, float32 e FLAC quando a suíte demonstrar compatibilidade. O decoder rejeita layouts desconhecidos com mensagem clara. Reamostrar apenas para modelos que exigem outra taxa, com regra explícita de compensação de atraso e retorno à taxa original.
- Projeto .oar.json: schema_version, source_ref e fingerprint, formato, seleções, perfil e cadeia ordenada. Guardar parâmetros e identificadores dos renders. Nunca aceitar caminhos de exportação de dentro de um projeto aberto, apenas destino confirmado na execução. Ao reabrir com fonte ausente, localizar manualmente e aceitar mediante mesma impressão. Se a fonte mudar durante o trabalho, invalidar o resultado antes da publicação.
- Cache descartável: blocos por canal identificados por fingerprint, versão do formato, janela, salto, origem do quadro, faixa visível e escala/resolução necessária. Guardar os valores espectrais independentes da paleta sempre que possível. Alterar cor não calcula FFT. Calcular o hash integral em segundo plano ao abrir. O primeiro painel pode usar cache temporário da sessão, descartado se tamanho, data ou identidade da origem mudarem antes de confirmar o hash. Usar cotas e descarte de dados antigos. O projeto e o WAV podem ser movidos sem depender do cache.
- Perfil: registro versionado com faixa em amostras, taxa, mapa de canais, janela, salto, resolução FFT, normalização e potência média por bin/canal. Rejeitar perfil incompatível e explicar como recapturá-lo. Salvar no projeto ou em arquivo próprio quando houver reuso confirmado.
- Arquivos de saída: escrever temporário na mesma unidade, validar tamanho/estrutura, fechar e publicar com operação sem substituição de destino. Em Windows, testar o caminho de renomeação para destino existente. Se houver cancelamento, falha ou pouco espaço, descartar apenas temporários conhecidos e deixar o original intacto.

### 2.2 Contratos de código

As assinaturas abaixo são alvos para a migração. Mantêm os três comandos existentes e o launcher. Separar módulos somente quando o primeiro consumidor ou teste existir.

| Arquivo | Responsabilidade e interface |
|---|---|
| audio.py | CLI existente. Converte argumentos em pedidos do motor, inclusive no modo legado. Erro legível e código de saída; sem decisões de DSP. |
| studio.py | Studio atual. Valida a intenção, exibe seleção, progresso e resultado e dispara a prévia. Áudio e disco pesado ficam fora do loop Tk. |
| oar/audio_io.py | probe(path: Path) -> AudioInfo; read_blocks(path, span: SampleSpan, block_frames: int) -> Iterator[AudioBlock]; write_wav_atomic(dest, info, blocks) -> RenderOutput. |
| oar/timeline.py | SampleSpan, FrequencyBand e AudioInfo. Validação, arredondamento, seleção por canal. Não depende de Tk nem de modelos. |
| oar/spectral.py | StftConfig, analyze_tile(reader, channel, span, config) -> SpectrogramTile; apply_mask e reconstrução em blocos. |
| oar/profile.py | learn_profile(reader, span, config) -> NoiseProfile; apply_profile(blocks, profile, strength_db) -> Iterator[AudioBlock]. O perfil e a máscara são operadores distintos. |
| oar/render.py | render(request: RenderRequest, on_event, is_cancelled) -> RenderResult; pode gerar treated e residual no mesmo alinhamento. |
| oar/jobs.py | JobStatus e controlador de um worker por vez. Progresso e cancelamento informados no processo principal. Adicionar apenas quando converter o worker que hoje vive no Studio. |
| oar/models.py | describe_model e make_model_adapter. Método adapter.process(reader, span, config) -> dict de nome para saída. Diretório de modelos, download opt-in e licença do artefato conferido por versão. |
| oar/project.py | Carrega e valida o manifesto .oar.json, resolve fonte e perfis e salva de forma transacional. |
| tests/ e benchmarks/ | Testes de contratos, avaliações e relatório reproduzível. Fixtures em código ou material autorizado. |

Exemplo do contrato de render entre Studio e CLI. Os frames são do arquivo original. A saída residual usa original − tratado, convenção explícita do nosso motor.

~~~json
{
  "schema_version": 1,
  "source": {"asset_id": "take-1", "rate_hz": 48000, "channels": ["L","R"]},
  "span": {"start_frame": 24000, "end_frame": 384000},
  "operations": [
    {"type": "profile_denoise", "profile_id": "room-noise", "limit_db": 10},
    {"type": "spectral_gain", "span": [48000,72000], "band_hz": [100,140], "gain_db": -6}
  ],
  "outputs": ["treated", "residual"]
}
~~~

### 2.3 Render, prévia e jobs

1. Validar pedido e preparar o bloco de entrada com contexto antes/depois suficiente para a janela e cada operador. Cada estágio informa se é sem estado, exige histórico ou exige look-ahead. Para operações recursivas/modelos com estado sem checkpoint, prévia exata reutiliza o render/cache desde o início ou executa a partir de um ponto de estado conhecido.
2. Ancorar janelas FFT em posições globais do arquivo para que deslocar a seleção não mude a grade da análise. Reconstruir com overlap-add, normalização explícita e tratamento de início/fim. Recortar o contexto só depois de compensar atraso e concluir a reconstrução.
3. Prévia A/B do mesmo intervalo, com mesma posição e parâmetros. Usar cache curto dos trechos renderizados. Enquanto a saída não estiver pronta, deixar claro qual prévia está disponível. Compensação de nível para comparação é opção de escuta e fica fora da exportação padrão.
4. O Studio começa com processo de trabalho separado e comunicação por eventos locais. Estados: queued → running → succeeded, failed ou cancelled. Erros identificam etapa e condição recuperável. Cancelamento é cooperativo entre blocos e deve encerrar subprocessos próprios se um decoder não responder. Um erro de GPU pode tentar CPU se habilitado e publicar a troca de provider; não pode publicar saída parcialmente processada como completa.
5. Para cada render relevante, registrar impressão da entrada, revisão do motor, parâmetros, modelo/pesos/backend, frames, taxa, duração de processamento, avisos e hashes da saída. O log de diagnóstico usa identificadores locais; exportação de log para suporte tem prévia e omite o áudio e caminhos completos por padrão.

## 3. Plano de execução por marcos

### P0 — Baseline e contrato, estimativa de 2–3 dias úteis

Arquivos: test_audio.py, benchmarks/run.py, benchmarks/fixtures.py e benchmarks/README.md. Base: main no commit registrado acima.

- [ ] Reexecutar a CLI e o teste de janela com um WAV estéreo. Arquivar versão do Python/FFmpeg, processador, RAM, disco e o log. Manter benchmark de voz privado.
- [ ] Gerar fixtures versionadas por semente: silêncio, impulso, tom por canal, L/R em oposição de fase, WAV truncado, perfil demasiado curto e voz/ruído pareados com origem autorizada.
- [ ] Criar comando de baseline que retorna JSON com taxa, frames, pico, RMS, tempo, memória, hashes das entradas e saída. Comparar resultados de uma mesma revisão em duas execuções. Definir as margens do ensaio antes de ajustar filtros.

**Aceite.** A versão atual passa a suíte e gera um relatório repetível. O P0 é um ponto de comparação, inclusive para refatorações.

### P1 — Leitura por blocos e espectrograma navegável, 5–7 dias úteis

Arquivos: oar/timeline.py, oar/audio_io.py, oar/spectral.py, audio.py, studio.py e tests/test_spectral.py. Depende de P0.

- [ ] Escrever testes de WAV grande, leitura parcial e split bit-exato com caminhos Unicode e espaços.
- [ ] Implementar leitura por blocos e split baseado em intervalos. Preservar a CLI antiga durante a migração.
- [ ] Escrever testes de eixo tempo/frequência, limite de Nyquist, cache de áreas sobrepostas, dois tons independentes e antífase.
- [ ] Gerar níveis de resolução para a janela visível e aplicar cache. Na UI, adicionar zoom, deslocamento e seleção que continue apontando para os mesmos frames ao trocar escala.
- [ ] Medir abertura, zoom e memória com arquivo referencial de 60 min. Confirmar a invalidação após edição externa da fonte.

**Aceite.** A janela responde enquanto o trabalho pesado roda e cada tom aparece em seu canal correto. A quantidade de áudio decodificada em RAM é limitada pelo lote e pelo cache, mesmo em arquivos longos.

### P2 — Restauração por perfil e edição espectral, 6–9 dias úteis

Arquivos: oar/profile.py, oar/render.py, oar/project.py, studio.py, tests/test_reconstruction.py e tests/test_profile.py. Pode especificar dados em paralelo com P1. Integração depende dos contratos de buffer e STFT de P1.

- [ ] Cobrir máscara unitária, impulso no primeiro/último frame, divisão em blocos irregulares, exportação fora de intervalo e reconstrução tratado + resíduo.
- [ ] Mover o DSP legado para a cadeia comum preservando seu comportamento. Depois medir variante com média em log, proteção de transientes e suavização da máscara. Escolher pelo ensaio, independentemente da técnica de referência.
- [ ] Implementar perfil por canal com reuso, limite de redução e aviso para seleção curta ou incompatível. Em seleção contaminada por fala, mostrar um aviso apenas quando houver detector validado para esse caso.
- [ ] Adicionar máscara retangular tempo-frequência com bordas suaves, resíduo, A/B sincronizado do trecho e exportação segura. Render e prévia compartilham operador, estado, parâmetros e condição de borda.
- [ ] Integrar projeto, histórico de operações e exportação. Testar reabertura, cancelamento, destino existente e fonte alterada.

**Aceite.** O usuário identifica um ruído no espectrograma, limpa somente o trecho, escuta o que foi removido, compara o mesmo intervalo e salva o resultado com o original preservado.

### P3 — IA local para fala, 6–9 dias úteis

Arquivos: oar/models.py, oar/jobs.py, oar/backends/voice.py, benchmarks/voice_eval.py, tests/test_model_contract.py e manifesto do modelo. Pode preparar corpus e avaliar dependências desde P0; integração usa P2.

- [ ] Definir entradas e saídas do modelo, proveniência, licença de código e pesos, SHA-256, taxa, shape, estado, atraso e tamanho. Validar pelo arquivo de distribuição oficial e pelos metadados aplicáveis.
- [ ] Medir DeepFilterNet e DPDFNet2 com os mesmos trechos. Preferir CPU como configuração mínima. Avaliar aceleradores depois, especificando versão/driver/provider.
- [ ] Implementar um adaptador para o vencedor. Tratar mono de forma explícita; para estéreo, avaliar se o processamento independente degrada imagem/compatibilidade mono. Qualquer downmix precisa ser opção identificada e testada.
- [ ] Adicionar prévia, progresso, limite de atenuação quando suportado ou mistura dry/wet com alinhamento e inspeção do resíduo. Regressões para saída NaN, silêncio longo, desalinhamento, memória e mudança de taxa.
- [ ] Manter modo clássico disponível quando o modelo não estiver instalado ou o peso estiver indisponível. O artefato do modelo é aquisição separada e verificada, com autorização do usuário para recuperar o arquivo.

**Aceite.** A IA tem benefício sobre o DSP em um conjunto representativo sem perda perceptível de consoantes nas amostras críticas. O fallback e o modo clássico funcionam com o computador desconectado após disponibilizar os pesos.

### P4 — Candidato a beta Windows e distribuição, 4–6 dias úteis

Arquivos: pyproject.toml quando for necessário empacotar, deps ou lock do ambiente, scripts/build_windows.ps1, .github/workflows/ci.yml, THIRD-PARTY-NOTICES e README.md. Depende de P2 e, para distribuir IA, de P3.

- [ ] Definir uma matriz de versões Windows/Python e uma build portátil para testes. Preparar em J. Usar pacote de FFmpeg rastreável ou exigir instalação à parte, conforme decisão de distribuição do build.
- [ ] Executar suíte e testes de instalação/execução da build portátil em máquina limpa. Verificar lançamento, áudio, seleção por teclado, arquivos inválidos, disk full simulado, Unicode e restauração após reiniciar.
- [ ] Publicar checksums, inventário de dependências/avisos e uma release beta após validação. CI executa testes sintéticos e não depende de uma GPU nem de mídia privada. Revisar regras de redistribuição do build concreto do FFmpeg antes de embuti-lo. [Orientação do FFmpeg](https://ffmpeg.org/legal.html)

**Aceite.** Build testada em ambiente Windows limpo, separação clara de pesos opcionais e evidências da release. O projeto continua utilizável com a CLI conhecida.

### P5 — Voz musical e acompanhamento, 7–12 dias úteis

Arquivos: oar/backends/stems.py, oar/jobs.py, studio.py, benchmarks/stems_eval.py e tests/test_stems_contract.py. O estudo começa em paralelo com P3 depois de fechar a interface de modelos; bloqueio de entrega é validação do adaptador e do corpus musical.

- [ ] Fixar o baseline MDX-Net ou alternativa com pesos verificáveis e licença adequada ao uso. Mapear shape, taxa, formato de inferência, tamanho de segmento e contexto.
- [ ] Processar com sobreposição, compensar atraso, limitar memória por lote e medir duração. Avaliar versão que estima os dois stems e versão com acompanhamento residual = mistura − vocal.
- [ ] Exportar dois WAVs alinhados e com a mesma contagem de amostras. Permitir solo, mute, escuta de vazamento e comparação com a mistura. Distinguir inconsistência da soma de contaminação de fontes.
- [ ] Rodar o ensaio com faixas autorizadas, modelos e modos documentados. Se houver export oficial do Moises/Audacity/ocenaudio, usar as mesmas entradas e configuração comparável. Só planejar quatro stems depois dos resultados.

**Aceite.** Voz e acompanhamento usáveis com critérios de vazamento, alinhamento, memória e tempo registrados. Quatro stems, baixa latência ao vivo e integração com DAWs viram projetos separados.

**Estimativa de esforço.** P0–P4 somam aproximadamente 23–34 dias úteis de execução, equivalentes a 5–7 semanas para uma pessoa dedicada quando corpus e hardware estão disponíveis. P5 soma 7–12 dias úteis. São estimativas de engenharia, sem prometer datas de release. Disponibilidade de pesos, preparação de dados e escuta de validação podem aumentar o prazo.

## 4. Banca de qualidade, privacidade e desempenho

| Tipo | O que se mede | Gate proposto antes de lançar |
|---|---|---|
| Integridade | Split L/R, amostras, duração, sample rate, fonte modificada, destinos existentes, cancelamento e saída interrompida. | Split identity bit-exato em PCM16. Máscara de identidade em float32 com erro máximo 1e-5. Zero gravações no original. Saída abortada não fica disponível como concluída. |
| Temporal | Alinhamento entre prévia e render, costuras, curta duração, bordas e delay do modelo. | Mesmo operador e região equivalentes dentro da tolerância; verificar com impulso e comparação numérica. Duração de stems igual à entrada. Ausência de salto previsto entre blocos. |
| Fala | SI-SDR em pares com referência, nível de fala, inteligibilidade, ruído e artefatos. | Avaliação cega com volume alinhado. Dar notas separadas para naturalidade de fala, ruído residual e qualidade geral. Revisar os piores casos. Usar P.835 como inspiração de desenho de ensaio, sem alegar conformidade formal. [ITU-T P.835](https://www.itu.int/itu-t/recommendations/rec.aspx?rec=p.835) · [SI-SDR](https://arxiv.org/abs/1811.02508) |
| Música | cSDR ou SI-SDR por stem, vazamento e artefatos audíveis. | Protocolo pré-registrado, mínimo inicial de 20 trechos autorizados, músicas/artistas de teste separados dos de ajuste, três ouvintes como piloto. Relatar distribuição, mediana e pior decil. Para afirmar superioridade, definir a margem, repetir com uma amostra maior e explicitar a dimensão em que houve ganho. |
| Performance | Tempo para abrir/zoom, latência até prévia, tempo de render/duração do áudio, RAM e VRAM. | Metas iniciais no PC de referência declarado no P0, SSD, PCM16 estéreo de 48 kHz: painel inicial em até 2 s e zoom em cache p95 até 150 ms. Meta de RAM adicional até 512 MiB para visualização de WAV de uma hora. Medir render e latência de cada modelo separadamente; fechar metas de IA só após referência empírica. |
| Privacidade e robustez | Mídia do usuário, caminhos, executáveis terceiros, erros, armazenamento e controle sobre dependências. | Render local sem upload; subprocessos com argv, sem shell; validar assinatura/hash quando aplicável; sem downloads implícitos ao abrir projetos; limpar os temporários do próprio job. Testar builds em caminhos comuns e documentar formatos suportados. |

### Protocolo de revisão

1. **Antes de implementar:** relatar o comportamento atual, teste que caracteriza a mudança e contrato afetado.
2. **Primeira revisão:** executar o teste específico e a suíte WAV existente. Revisar matemática, bordas, CPU/RAM, erros de IO, compatibilidade de sessão e ausência de novos arquivos privados no diff.
3. **Reanálise integrada:** render pela CLI e pelo Studio com o mesmo pedido. Repetir benchmark com a mesma máquina/versões. Confirmar cancelamento no meio do processamento, erro de modelo, recuperação e exportação.
4. **Aprovação:** registrar commit, comandos, resultados e limites reproduzíveis. Um número isolado de redução de ruído não aprova um filtro se a voz ficar mais artificial. Não declarar paridade com terceiros sem executar a comparação acordada.

## 5. Handoff para o primeiro ciclo

[Prompt completo para os agentes](2026-12-07-open-audio-restore-handoff.md).

Começar pelo P0 e depois abrir uma mudança pequena para o P1. Use o checkout em J, leia audio.py, studio.py e test_audio.py. Execute rtk proxy python test_audio.py. Guarde logs e mídia em test-output/ ou na bancada local autorizada. Na primeira entrega, trocar apenas a leitura monolítica do split por blocos com saída PCM16 bit-exata e comprovar com os testes novos e existentes. A segunda entrega usa o mesmo leitor para os primeiros blocos interativos do espectrograma. Preserve os comandos atuais e faça cada commit corresponder a uma tarefa verificável.

Referências de implementação: [FFT do NumPy](https://numpy.org/doc/stable/reference/routines.fft.html) · [Providers do ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/) · [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) · [DPDFNet](https://github.com/ceva-ip/DPDFNet) · [MDX-Net](https://github.com/kuielab/mdx-net-submission).

## 6. Complemento WavePad — linha do tempo, regiões e histórico

### Retomada da implementação

Durante a revisão, o checkout em J estava na branch feat/p1-chunked-wav-split. Os commits 0816f1b e 552c087 já continham, respectivamente, leitura PCM16 por blocos com split L/R e espectrograma com cache, zoom e pan. Havia trabalho de P2 em curso em studio.py, audio.py e nos módulos profile, project e render. Esta fotografia descreve o código encontrado; confirme o HEAD e a suíte no início da próxima sessão. Preserve e continue o trabalho em andamento. Se usar um clone que contém apenas main, recupere a branch de trabalho do chat que implementou P1 antes de retomá-lo.

### Base da referência

Os quatro comandos de zoom do WavePad convergem em uma atualização comum de intervalo; o caminho de zoom na seleção testa as duas posições antes de delegar. A lista de regiões converte duas posições em texto para cada registro. Os caminhos de desfazer/refazer e o gerenciador de histórico têm pontos de entrada identificáveis. O formato de armazenamento e a política do cache permanecem em aberto. Os hashes, chamadas e offsets conferidos estão em test-output/wavepad-static/verified-timeline-trace.json na bancada local. [Linha do tempo WavePad](https://help.nchsoftware.com/help/en/wavepad/win/screenref.html) · [Marcadores e regiões](https://help.nchsoftware.com/help/en/wavepad/win/bookmarks.html) · [Desfazer e refazer](https://help.nchsoftware.com/help/en/wavepad/win/undoredo.html)

### P1 complementar — uma janela de visualização para todas as camadas

- [ ] Reusar SampleSpan, pixel_to_frame, frame_to_pixel, zoom_span e pan_span já encontrados no Studio. Uma única janela [view_start, view_end) controla a régua, a forma de onda de detalhe, o espectrograma e seus overlays de cursor e seleção. O zoom no ponteiro preserva o frame sob o ponteiro dentro do limite imposto pela borda do arquivo. Ao chegar ao início ou fim, ajustar a janela inteira mantendo seu comprimento quando possível.
- [ ] Acrescentar uma visão geral navegável. Produzir min/max por coluna e por canal lendo blocos limitados; um impulso de uma amostra deve continuar visível. Usar o leitor já implementado. Calcular em segundo plano, com limite de memória e cancelamento ao abrir outra fonte. Reutilizar os dados cruzados em deslocamentos sobrepostos; resultados de uma solicitação antiga só podem atualizar a vista se a versão da fonte e a geração da visualização ainda corresponderem.
- [ ] Acrescentar zoom na seleção e retorno à visualização integral ao lado do zoom e pan atuais. Zoom vertical de waveform altera apenas escala de exibição. Seleção vazia deixa a vista intacta e recebe indicação apropriada. Nenhum gesto de navegação cria uma entrada no histórico de edição.

**Aceite.** Zoom por cursor e por seleção, cliques na visão geral, pan perto das bordas e alternância waveform/espectrograma mantêm a mesma seleção em frames. Testar arquivo curto, largura mínima, alta ampliação, antífase e impulso de uma amostra. Verificar que um resultado assíncrono atrasado da fonte anterior não substitui a vista atual. Medir abertura e reuso de cache no mesmo arquivo do benchmark P1.

### P2 complementar — regiões persistentes e histórico não destrutivo

- [ ] Integrar às classes de projeto e render já em curso. Um marcador é id, frame e rótulo. Uma região é id, início, fim exclusivo, rótulo e opcionalmente canais. Use o ID para identidade; nomes podem repetir e duas regiões podem se sobrepor. Validar limites, seleção não vazia e mapa de canais. Guardar os metadados no projeto com a identidade da fonte. Projetos antigos devem abrir com listas vazias ou passar pela migração prevista pelo schema.
- [ ] A lista de regiões deve criar a partir da seleção corrente, selecionar de volta, renomear, excluir e escutar. Prévia A/B, loop e exportação usam o mesmo SampleSpan. A primeira entrega privilegia uma região por ação. Montagem de várias regiões, crossfade e lote podem ser incrementos independentes após o render individual.
- [ ] Introduzir uma revisão de edição apenas ao concluir um comando, inclusive ao terminar um arraste de edição editável. Use estados de metadados ou comandos reversíveis já compatíveis com a estrutura de Project. Uma nova edição depois de desfazer descarta o caminho de refazer. Falha de validação, cancelamento ou erro de render não desloca o cursor do histórico. O projeto salva atomicamente a revisão ativa; persistir a pilha de desfazer entre sessões fica condicionado a uma extensão testada do schema. Cada render fixa sua revisão e o resultado só é apresentado como atual quando corresponde a ela.
- [ ] Manter o layout visual original do open-audio-restore. Utilize os fluxos funcionais da referência em uma interface própria.

**Aceite.** Criar uma região, renomear, excluir, desfazer/refazer e salvar/reabrir preservam ID, rótulo e limites. Uma revisão nova depois de undo invalida redo. Preview/exportação concordam no intervalo e canais. Um projeto legado sem marcadores abre. Alteração de zoom ou seleção não aparece na pilha. Cancelamento ou erro preserva a revisão anterior e o hash da fonte. Verificar que trocar de revisão durante um render impede apresentar saída antiga como resultado da revisão nova.

### Ordem para a equipe em atividade

1. Termine e revise o P2 em andamento, incluindo a compatibilidade da sessão e a paridade de prévia/exportação. Use os módulos, testes e contratos existentes.
2. Enquanto o contrato de projeto é estabilizado, prepare testes puros da transformação frame/pixel e da agregação min/max. Integre a visão geral quando a pessoa responsável por studio.py liberar esse arquivo.
3. Aplique a seção de regiões/histórico na sequência, começando por persistência e testes de ida e volta da revisão. Depois, conecte a interface.
