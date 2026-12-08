# Continuação da seção 6 — validação de integração

Datas da rodada: 2026-12-07–08 (America/Sao_Paulo). Checkout: unidade J, branch `feat/p1-chunked-wav-split`.

O handoff descrevia P2 em andamento, mas o checkout já continha P2 (`d65e467`), visão geral/regiões/histórico (`34c36fb`) e a fundação P3 (`6df5d8e`). A integração partiu de `316278c`. Durante o trabalho entrou o commit externo `07289bf`, atualizando o diário, e apareceram alterações concorrentes de stems, diagnóstico e distribuição. Esses arquivos e os dois planos previamente modificados foram preservados e não incluídos nos commits desta integração.

## P2 e contratos

Commit `b305d4f`: seleção explícita e ordenada de canais na prévia e exportação; cancelamento durante a escrita e antes da publicação; verificação da fonte e rollback das saídas; cópias independentes dos snapshots do histórico; persistência da revisão ativa e SHA-256 opcional no projeto.

Projetos antigos abrem com revisão 1 e listas de marcadores/regiões vazias quando omitidas. A pilha de desfazer permanece apenas na sessão. Realocação exige SHA-256 conhecido: tamanho, taxa e duração iguais não demonstram identidade. Um projeto antigo sem hash ainda abre no caminho original; para permitir realocação futura, reabra com o original disponível, aguarde sua verificação e salve novamente.

## Visão geral e detalhe

Commit `af1e687`: espectrograma e waveform rejeitam fonte modificada durante o cálculo, e a waveform respeita cancelamento após a última leitura. A quota dos picos considera os objetos Python dos tiles, em vez de contar apenas um payload PCM16 hipotético. Bordas parciais são lidas por blocos e agrupadas por bucket, evitando mostrar em uma coluna um pico que está fora dela ou fora da janela.

## Studio

Commit `559edfd`: A/B, resíduo, loop e exportação compartilham frames e canais. Callbacks atrasados são rejeitados após mudança de fonte, seleção ou revisão. Edições de metadados invalidam resultados anteriores. Marcadores têm ações de criar, navegar, renomear e excluir; navegação não cria revisão. O cursor de navegação é comum entre detalhe e visão geral. Hash e abertura/verificação de projeto rodam em worker.

## Comandos e resultados

- `rtk proxy python test_audio.py`: passou antes e depois; redução de ruído 9,26/9,15 dB e razão do tom alinhado 1,000. Split e hash da fonte preservados.
- `rtk proxy python -m unittest discover -s tests -v`: baseline de 78 testes passou em 62,411 s. Nenhuma falha prévia da suíte foi encontrada.
- Suíte integrada final: 108 testes passaram em 93,731 s, incluindo 25 regressões desta integração e os testes concorrentes de stems presentes naquele momento. Essa execução valida contratos sintéticos; não demonstra qualidade perceptiva dos stems.
- `rtk proxy python -m unittest discover -s tests -p 'test*continuation.py' -v`: 25 regressões passaram. As falhas foram reproduzidas antes das correções.
- `rtk proxy python test-output/continuation-integration/run_acceptance.py`: WAV sintético retido, split bit-exato com blocos de 137 frames, impulso visível em antífase por canal, região `[1234,9876)` reaberta com ID/revisão, prévia igual ao WAV PCM16 mono do canal R e SHA original inalterado.
- `rtk proxy python test-output/studio-continuation/smoke.py`: Tk real abriu fonte, aguardou overview/espectrograma/hash, alternou waveform e espectrograma, navegou, criou marcador/região e salvou/reabriu. Nenhum erro de callback; SHA original preservado.
- A revisão cruzada verificou a agregação da waveform contra leitura direta em dois canais e intervalos desalinhados. Os testes persistentes e seus logs são a evidência reproduzível desta entrega; verificações exploratórias sem log não entram na contagem da suíte.
- `rtk git diff --check`: passou.

Logs, WAVs e scripts locais ficam em `test-output/continuation-baseline/`, `test-output/core-continuation/`, `test-output/continuation-waveform/`, `test-output/studio-continuation/` e `test-output/continuation-integration/`. São artefatos locais ignorados pelo Git. O contexto inicial e o diff dos documentos previamente modificados foram guardados antes das edições.

## Limites

A primeira execução do benchmark sintético de 60 minutos foi interrompida pelo runner (`runner pipe closed before exit`) antes de produzir relatório. Ela não demonstra tempo de abertura nem latência de cache. O arquivo sintético PCM16 estéreo de 48 kHz, 172.800.000 frames e 691.200.044 bytes permaneceu na bancada local. A tentativa com `tracemalloc` também foi encerrada para evitar confundir custo de instrumentação com tempo de uso.

Sem avaliação auditiva nesta rodada. O cursor implementado representa navegação, sem rastrear a posição de reprodução do dispositivo. A verificação SHA antiga descarta seu resultado após trocar de fonte, mas pode continuar sua leitura em segundo plano. O fingerprint rápido da sessão usa tamanho/data; a conferência integral de conteúdo ocorre na abertura de projetos com SHA. A quota de tiles não inclui todo o overhead de chaves e do `OrderedDict`, e não é um teto de RAM do processo. O render existente acumula o intervalo solicitado em memória apesar das leituras por blocos: exportar gravações inteiras muito longas ainda exige medir RAM e evoluir o DSP para streaming. O benchmark histórico P1 não pode ser comparado diretamente sem sua fonte original.


## Retomada G0 e G1 — 2026-12-08

A LRU de bordas foi revisada e registrada no commit ab26482. A suíte anterior passou com 110 testes. No WAV sintético de 60 minutos, o primeiro ensaio isolado com 30 deslocamentos distintos mediu p95 de 540,34 ms, acima da meta proposta de 150 ms; overview frio 35,84 s e pico de processo 28,63 MiB. O teste mede o motor, não o painel Tk, e a unidade J não foi caracterizada como SSD. Perfil identificou cerca de 1.024 leituras de borda e aberturas repetidas por interação; há otimização em teste. Relatório local: test-output/g0-benchmark/pan-distinct-60min.json.

G1: projeto limita JSON e bloqueia caminhos perigosos e fontes remotas ou links implícitos; Studio pede religação explícita, preservando validação por hash. Commit a4ed0c7. A suíte integrada passou com 129 testes em 149,336 s (test-output/integration-g1/suite.log), antes das alterações posteriores em avaliação. Mapeamento de drive foi testado com mock; não foi testada unidade remota física. A inspeção de caminhos não elimina uma corrida de substituição por atacante local.

A tentativa de manter um único handle do WAV reduziu aberturas no teste unitário, mas não demonstrou melhora: p95 de 731 ms em 30 pans distintos naquela execução. Foi revertida. Uma hierarquia compacta de min/max por canal, com folhas de 256 frames e leitura exata das bordas, é candidata a investigar no G2; demanda varredura inicial, orçamento de cache e testes de invalidação e cancelamento. Nenhuma estimativa comprova atingir 150 ms.

O backend de voz e render clássico agora tratam cancelamento, mudança de fonte e exceção no callback final dentro do rollback de publicação (commit 534cfb2). Suíte integrada final: 131 testes em 127,548 s, log test-output/integration-g1/suite-final.log. Esta evidência não cobre a implementação concorrente de stems como inferência real nem substitui ensaio auditivo.


## G2 — Pan, Studio e documentação Hollyland

Cache de bordas com índice min/max em blocos de 64 frames: commit 4c5c58c. Em 30 pans distintos, dois canais, 512 colunas e zoom 1/16 de WAV sintético de 60 min, mediana 71,49 ms e p95 101,24 ms; overview frio 9,48 s, pico do processo 59,52 MiB. SHA original preservado. Benchmark motor, não UI; unidade J não confirmada SSD e dados sintéticos constantes. PCM de borda permanece em RAM até evicção/clear; quota não inclui todo overhead transitório. Log local test-output/pan-g2-index/pan-distinct-60min.json.

Suíte integrada: 142 testes aprovados em 54,708 s, test-output/g2-final/suite.log, incluindo stems com runner simulado ainda não integrado em commit. O Studio exibiu combos readonly com contraste inadequado; correção e teste Tk de contraste commit e7421cc. Inspeção visual de gestos foi interrompida por atividade do usuário; smoke Tk anterior cobriu fluxo com janela oculta. Artigo Hollyland e imagens: commit 56e294d; figuras conceituais têm legendas esclarecendo limites das afirmações.


## Continuação G1/G2 — orçamento e instalação

O render clássico passou a estimar memória antes de ler o trecho: limite padrão configurável de 512 MiB. O WAV sintético de 60 minutos foi rejeitado antes de leitura/publicação; esta proteção não substitui streaming nem impõe teto de RSS. Commit 93f6a6f; testes unitários e reconstrução aprovados.

A suíte integrada no checkout de trabalho executou 149 testes em 64,492 s, com um teste de empacotamento pulado por ausência de setuptools no Python 3.14. O teste de wheel foi executado separadamente com Python 3.13/setuptools 83: construiu e instalou offline e executou CLI/import Studio fora do checkout. A correção de pyproject e os testes de stems ainda pertencem ao conjunto não rastreado em revisão; não indicam release nem inferência real. Stems simulados passaram 14 testes de rollback/cancelamento; modelos, licenças e hashes reais ainda precisam de validação. Logs: test-output/g3-integration e test-output/g1-stems.


## Continuação — streaming, stems e pacote

O commit bc849f9 adiciona leitura por blocos para exportação sem efeitos quando o orçamento do render integral seria excedido, com seleção de canais e rollback. Para perfil de ruído a prévia parcial agora recompõe o estado desde o início, corrigindo divergência em relação ao trecho do render completo; isso pode exigir mais RAM e tempo em seleções tardias. Streaming do DSP com perfil/máscara e de return_samples ainda não está implementado.

A suíte integrada no checkout de trabalho executou 160 testes em 100,605 s, com um teste de pacote pulado pelo Python 3.14 sem setuptools. Incluiu stems locais com runner simulado não integrados no commit; 17 testes de stems passaram separadamente e não comprovam inferência real nem licença de pesos.

O teste do wheel em Python 3.13 abriu o launcher Tk oculto e verificou desinstalação preservando WAV; repetição sobre árvore limpa em curso. O Studio instalado usa diretório temporário do sistema para prévias e arquivos de trabalho, possivelmente em C:; assegure espaço e proteção adequados. O teste não equivale a máquina limpa ou inspeção visual.


## Streaming DSP e ensaio MDX — 2026-12-08

Perfil de ruído é calculado durante a leitura em blocos (5ba1be0). Render com perfil e máscara usa buffers limitados e temporários por canal quando o processamento integral excederia o orçamento (8d35b06). Cinco regressões verificaram equivalência PCM com render integral, bordas, ordem de operações, canais, cancelamento, fonte alterada e falha de escrita/retomada. return_samples=True continua materializando os arrays; a captura do perfil não tem cancelamento cooperativo próprio. Temporários PCM são escritos em claro no diretório do destino e podem permanecer após falha abrupta. Não há pré-reserva de espaço em disco.

A suíte no checkout de trabalho passou 168 testes em 80,678 s, com um teste de empacotamento pulado. Incluiu arquivos de stems locais não integrados. Benchmark sintético de 5/20 s mono a 8 kHz e FFT256 indicou pico adicional próximo de 1 MiB em cada processo; não é prova para arquivo longo nem métrica de qualidade. Logs em test-output/dsp-stream-final e test-output/dsp-stream-full.

MDX ONNX local foi executado offline através de ferramenta externa em WAV sintético estéreo de 3 s; produziu dois stems finitos, com diferença máxima de 74 unidades PCM entre sua soma quantizada e a entrada. O ensaio não valida integração no adaptador do projeto, separação de voz ou música, nem licença/proveniência oficial dos pesos. Checkpoint BS-RoFormer não foi executado por falta de verificação. Evidências locais em test-output/model-validation.

Não foi encontrada VM Windows limpa disponível. O wheel passou em ambiente virtual no host com Tk oculto; isso não conclui o gate de máquina Windows limpa, inspeção visual e instalação em sistema independente.
