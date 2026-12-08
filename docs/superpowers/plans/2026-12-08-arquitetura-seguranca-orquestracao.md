# Plano consolidado — open-audio-restore

## 1. Consolidação de Descobertas e Escopo

**Objetivo:** transformar o motor existente em um restaurador desktop local para Windows, com edição não destrutiva, canais preservados, restauração de diálogo e, após validação própria, separação de voz musical/acompanhamento. Este documento consolida e atualiza a ordem de execução do plano de 2026-12-07; não declara seus marcos integralmente concluídos.

**Inventário verificado em 2026-12-08:**

| Item | Evidência / estado |
|---|---|
| Checkout e branch | `J:/PROJETOS/open-audio-restore`, `feat/p1-chunked-wav-split`; HEAD observado `559edfd`. |
| P1 | `0816f1b`: PCM16 por blocos e split L/R; `552c087`: espectrograma com cache e navegação. |
| P2 e complemento WavePad | `d65e467` e `34c36fb`: perfil, máscara, resíduo, projeto, overview, regiões e histórico existentes. |
| Correções integradas nesta rodada | `b305d4f`: canais/render/revisão/hash/snapshots; `af1e687`: vistas e min/max exatos; `559edfd`: Studio, A/B, marcadores e callbacks. |
| Testes | Baseline 78 testes/62,411 s; última suíte integrada 108/93,731 s; legado aprovado antes/depois; Tk real com janela oculta salvou/reabriu projeto sem erros de callback. |
| Alteração mais recente da waveform | LRU de resumos exatos de borda ainda **sem commit**; 7 regressões e 8 testes existentes passaram localmente, mas falta suíte integrada e revisão final após essa alteração. A contagem 108 não é evidência dessa versão. |
| Medição de 60 minutos | WAV sintético local de 691.200.044 bytes preparado. Tentativas interrompidas/encerradas sem relatório conclusivo; nenhuma latência atual de 60 minutos é aceita como comprovada. |
| P3 | Contratos/adaptadores/fallback existentes; hashes `0…0` e `1…1` nos manifestos de fala são fictícios. Modelos reais não estão aprovados por essa evidência. |
| P5/distribuição concorrentes | `stems.py`, `diagnostics.py`, `pyproject.toml`, CI e avisos presentes como trabalho não integrado; preservar autoria e diffs. Manifestos stems usam hashes `3…3`/`4…4`; execução nativa exige runner específico. |
| Documentos | Plano original, handoff, `docs/experiments-log.md` e `docs/continuation-validation.md`; logs e mídia sintética em `test-output/` na unidade J. Binários/dumps das referências permanecem na bancada local. |

**Aprendizados do áudio real:** antífase quase perfeita exige análise por canal; somar L+R pode cancelar a gravação. A v2 de limpeza foi aprovada auditivamente naquele caso. A v3 MDX-Net foi reprovada por vazamento vocal amplificado no instrumental. A v4 BS-RoFormer tem métricas e custo CPU registrados, sem aprovação auditiva registrada. Ganhos de banda de +9/+11 dB e voz de −5/−6 dB são ajustes daquele experimento, não presets universais. Contagem de amostras saturadas menor não prova reconstrução correta de clipping. A alegação de aceleração GPU de 15–20× permanece hipótese até ensaio no hardware real.

**Escopo de entrega:** WAV PCM16 mono/estéreo; timeline por frames; overview/detalhe/cursor; perfil/máscara/resíduo; regiões/marcadores; projeto versionado; undo/redo de edições; exportação segura; diagnóstico de antífase/clipping; build Windows reproduzível. IA de fala e dois stems entram somente após gates independentes. PCM24/float32/FLAC, quatro stems, DAWs, captura ao vivo e colaboração remota ficam fora do primeiro beta.

**Riscos que bloqueiam avanço:** publicação de saída IA sem a mesma proteção final do render clássico; uso de modelos sem proveniência/licença/hash reais; acumulação do intervalo inteiro em RAM; cancelamento de inferência sem deadline; falta de ensaio perceptivo e de instalação limpa. Não existe bloqueio que impeça elaborar este plano; nenhum download ou publicação é necessário agora.

## 2. Arquitetura de Construção e Engenharia

**Decisão de stack:** manter Python 3.12+ e Tkinter, com matriz de compatibilidade explicitamente testada. CLI e Studio usam o mesmo motor. NumPy e ONNX Runtime entram como extras opcionais verificados; PyTorch/audio-separator ficam isolados no ambiente experimental enquanto necessários. FFmpeg/ffprobe são executáveis rastreáveis com argumentos em lista, sem shell. Não introduzir servidor, REST, autenticação própria ou banco de dados no produto local atual.

```mermaid
flowchart LR
  UI[Studio / CLI] --> V[Validação e pedido imutável]
  P[Projeto JSON / revisão] --> V
  S[WAV original somente leitura] --> IO[Leitor por blocos]
  IO --> C[Cache waveform e espectrograma]
  C --> UI
  V --> J[Controlador de jobs e identidade]
  J --> W[Worker DSP / modelo aprovado]
  IO --> W
  W --> T[Temporários do job]
  T --> Q[Formato, hash, cancelamento e fonte]
  Q --> O[Prévia / WAV publicado sem sobrescrita]
  O --> UI
```

**Persistência:** `.oar.json` transacional guarda referência/hash da fonte, formato, seleções, perfis, operações ordenadas, regiões, marcadores e revisão ativa. Cache é descartável; não contém autoridade sobre o projeto. Undo/redo permanece na sessão. Evolução de schema exige migração testada; versões futuras desconhecidas são rejeitadas sem modificar o arquivo. Não persistir pilhas de undo nesta fase.

**Módulos e propriedade:**

| Caminho | Responsabilidade |
|---|---|
| `audio.py`, `studio.py` | Adaptar intenção da CLI/UI para contratos do motor; Studio tem um único editor por integração. |
| `oar/timeline.py`, `oar/audio_io.py` | Frames/intervalos/canais, validação WAV, leitura limitada e split bit-exato. |
| `oar/spectral.py`, `oar/waveform.py` | Tiles/caches limitados, min/max exatos por canal, transformações independentes de Tk. |
| `oar/profile.py`, `oar/render.py` | Perfil, STFT global, operações, prévia/exportação e publicação transacional. |
| `oar/project.py`, `oar/history.py` | Schema/migração/hash, snapshots independentes, revisão monotônica e invalidação de redo. |
| `oar/jobs.py` | Estado/progresso/cancelamento; migrar trabalho pesado para processo controlado, mantendo um render pesado por vez. |
| `oar/models.py`, `oar/backends/voice.py`, `oar/backends/stems.py` | Manifestos aprovados, verificação, inferência específica, estados/delay/providers e dois stems. |
| `oar/diagnostics.py` | Medições por canal, correlação e indicação de clipping; não aplicar correção automaticamente. |
| `tests/`, `benchmarks/` | Fixtures sintéticas, testes de contratos/robustez, ensaios de áudio e performance. |
| `pyproject.toml`, `scripts/build_windows.ps1`, `.github/workflows/ci.yml`, `THIRD-PARTY-NOTICES.md` | Empacotamento, locks, instalação e release; script de build é entrega planejada. |

**Contratos concretos a preservar:**

```python
SampleSpan(start_frame: int, end_frame: int)  # [início, fim), frames da fonte
read_blocks(path, span=None, block_frames=65536) -> Iterator[AudioBlock]
RenderRequest(source, span=None, operations=(), channels=None,
              outputs=("treated",), output_paths=None,
              profiles=None, config=StftConfig(),
              block_frames=65536, expected_fingerprint=None)
render(request, *, on_event=None, is_cancelled=None,
       return_samples=False) -> RenderResult
load_project(path) -> Project
save_project(path, project) -> Path
resolve_project_source(project, candidate_path=None) -> Path
```

As linhas acima abreviam os campos do dataclass; consumidores devem usar argumentos nomeados. `channels=None` mantém a fonte; `(1,)` exporta somente R como mono; `(1,0)` reordena explicitamente. Região, seleção, escuta e exportação reutilizam o mesmo intervalo/mapa. Identidade de render planejada em `oar/jobs.py`: `source_sha256`, `source_generation`, `revision_id`, `request_hash`. A identidade de vista acrescenta `view_generation`; uma prévia para escuta fixa também a seleção. Hash do pedido usa serialização canônica de operações, perfis, canais e configuração. A UI valida identidade antes de publicar callbacks; comparar só nome do arquivo é insuficiente.

**Buffer:** conservar `AudioBlock.pcm16` bruto no split. O alvo do DSP é planar float32 normalizado `[canal, frame]`, com conversão explícita e quantização apenas na saída. O backend legado em escala PCM/arrays double permanece como referência de regressão durante a migração; não misturar escalas silenciosamente. Operações temporais declaram contexto/look-ahead/estado; STFT fica ancorada na grade global. Prévia exata começa em estado conhecido, não reinicializa filtros recursivos arbitrariamente no início da seleção.

**Segurança e dados:**

- Fronteiras não confiáveis: WAV/JSON/modelo recebidos, caminhos do projeto, decoder externo e arquivos de distribuição. Executar como usuário comum; não prometer proteção contra administrador/conta Windows já comprometida.
- Projeto JSON: teto inicial 16 MiB, profundidade 32, 10.000 marcadores/regiões no total e 1.000 operações. Acima disso, erro recuperável sem alterar projeto. Ler com limite e validar estrutura antes de percursos recursivos.
- Não acessar automaticamente UNC, URLs ou namespaces de dispositivo vindos do JSON. Mídia de rede exige seleção explícita, acesso controlado e, para processamento isolado, cópia local autorizada. Testar também caminhos de rede mapeados.
- Destinos são escolhidos na execução e nunca executados de dentro do projeto. Preservar a rejeição atual de chaves de exportação; detectar fonte/destino iguais, aliases, links e destino existente; temporários exclusivos na mesma unidade e rollback apenas de arquivos pertencentes ao job.
- Workers de modelo/decoder: sem rede e sem credenciais, leitura da fonte e do artefato aprovado, escrita apenas no diretório do job. Processo separado sozinho não é sandbox: aplicar restrições do SO/Job Object e testar sua efetividade. Cancelamento cooperativo entre blocos; após 2 s sem resposta, encerrar o processo filho próprio, não processos globais.
- Recursos: estimar buffers e espaço de saída antes do render; recusar operações fora do orçamento. Meta inicial de pico adicional do worker de DSP clássico: 512 MiB. IA recebe orçamento separado medido por modelo e hardware antes de habilitar.
- Modelos: hashes reais obtidos de distribuição confiável; hash demonstra identidade, não segurança nem licença. Fechar a janela entre verificar e carregar: cópia aprovada em diretório protegido do usuário, sem substituição durante o job, conferida imediatamente antes de uso. Não abrir checkpoints arbitrários enviados pelo projeto. O próprio PyTorch trata modelos não confiáveis como execução de código: [política de segurança](https://github.com/pytorch/pytorch/blob/main/SECURITY.md).
- Conta Windows e ACL do workspace são autenticação/autorização atuais. Criptografia de mídia em repouso depende de volume criptografado configurado pelo operador, incluindo temporários; não implementar criptografia caseira nem declarar que o aplicativo já criptografa. Se surgir segredo, usar Credential Manager/DPAPI; nunca JSON ou Git.
- Áudio e projetos podem conter dados pessoais e conteúdo sensível. Sem uploads/telemetria por padrão; corpus de avaliação com origem/autorização registrada; diagnóstico exportável sem áudio, transcrição, caminhos absolutos ou hash identificável da mídia por padrão. Retenção de temporários: apagar os do próprio job ao terminar; após crash, oferecer recuperação/limpeza somente de diretórios com manifesto de propriedade. Sem prometer apagamento físico em SSD/backups.
- Documentar finalidade, acesso, retenção e solicitações de eliminação para uso organizacional. Rodar localmente não certifica conformidade LGPD/GDPR. A classificação depende dos dados e do tratamento: [LGPD, texto oficial](https://planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709compilado.htm).

## 3. Melhorias Proativas no Projeto

| Prioridade | Mudança concreta | Ganho e aceite |
|---|---|---|
| Imediata | Congelar inventário: HEAD, staged/unstaged, donos, logs e hashes dos arquivos tocados. Aceitar/rejeitar separadamente LRU de bordas, stems e infraestrutura. | Evita misturar trabalho concorrente ou declarar candidato como entrega aprovada. |
| Imediata | Fazer voice/stems usar o mesmo contrato de publicação/cancelamento/fonte do render clássico. | Teste injeta cancelamento antes/depois da quantização, durante escrita e antes da última publicação; nenhuma saída parcial fica concluída. |
| Imediata | Concluir revisão da LRU de bordas; manter min/max exatos e quota total compartilhada. | Pedido idêntico não relê áudio quando os dados cabem na quota; alteração da fonte e cancelamento invalidam todos os níveis. |
| Imediata | Limitar JSON/caminhos e orçamento de jobs, com fixtures hostis e de disco cheio. | Erro previsível em vez de congelamento, acesso de rede inesperado ou exaustão de RAM/disco. |
| Próximo ciclo | Streaming real de render/inferência e um controlador comum de jobs; checkpoints de operadores quando necessários. | Leituras em blocos passam a significar memória limitada do pipeline inteiro; prévia/exportação mantêm estado e grade idênticos. |
| Próximo ciclo | Diagnóstico de antífase/clipping com ação explícita; declip antes da atenuação, validando o detector na escala efetiva do sinal. | Evita downmix destrutivo; compara canais sem alterar fonte. Não transformar uma correlação negativa em correção automática universal. |
| Antes de habilitar IA | Separar manifestos experimentais de catálogo instalável; validar peso, licença, shape, taxa, estado/delay e runner real. | IA indisponível mostra estado honesto; nenhuma saída dry/bypass aparece como voz restaurada ou stem separado. |
| Antes do beta | Fixar dependências testadas e hashes; actions por SHA; FFmpeg rastreável; SBOM/avisos; testar wheel/portátil em Windows limpo. | Reprodutibilidade e instalação funcional, inclusive entrypoints de `audio.py` e `studio.py`. |

Para áudio real, comparar tratamentos em volume alinhado, ouvir stems isolados e a mixagem, medir vazamento após o ganho pretendido. Limitador com auto-makeup desativado e zero saturação são requisitos técnicos do preset final; não são prova de naturalidade. Evitar abertura estéreo artificial como compensação automática para separação ruim.

## 4. Plano de Orquestração e Delegação para Agentes

**Regra de execução:** integrador + no máximo três agentes simultâneos nesta infraestrutura. Um único dono por arquivo; revisores não editam os arquivos que auditam. Trabalho que altera contrato é integrado antes dos consumidores. Agentes usam `rtk`, preservam alterações existentes e guardam evidência em `test-output/<tarefa>/` na unidade J. Novos worktrees seguem a política do ambiente; não mover o checkout sujo nem sobrescrever trabalho concorrente. Cada tarefa termina com um teste que reproduzia a falha, implementação mínima, teste verde e um commit localizado após revisão.

| Agente / arquivos | Tarefas e dependências | Entregável |
|---|---|---|
| Integrador / contratos | Congelar G0, aceitar candidatos, arbitrar contratos e exclusividade de `studio.py`; autorizar cada gate. Sequencial nos pontos de passagem. | Matriz de donos, registro de decisões, ordem dos commits, relatório integrado e pendências explícitas. |
| Motor DSP e I/O / `audio_io.py`, `render.py`, `profile.py`, `jobs.py` | Unificar publicação e projetar streaming/estado; definir identidade/worker. Começa pelo clássico após G0. IA depende da interface publicada. | Código + testes de paridade/bordas/cancelamento, benchmark RAM/tempo, contrato documentado. |
| Studio e timeline / `studio.py`, `timeline.py`, `waveform.py`, `spectral.py` | Aceitar LRU primeiro, medir cache, teclado/seleção/cursor e callbacks; integrar jobs quando contrato estabilizar. Não competir por `timeline.py` sem passagem formal. | Diff UI, testes puros/assíncronos, smoke Tk e checklist visual/teclado com reprodução. |
| AppSec e QA / testes e revisão; `project.py` somente após receber propriedade | Modelar ameaças, preparar JSON/WAV/caminhos hostis, revisar cancelamento/TOCTOU/logs; hardening de schema com aprovação do contrato. Começa em paralelo com DSP/UI. | Achados com arquivo/linha/reprodução/severidade; regressões e relatório de correção/reteste. |
| IA e avaliação / `models.py`, `backends/voice.py`, `backends/stems.py`, `diagnostics.py`, benchmarks de áudio | Verificar artefatos/licenças sem baixar automaticamente; definir runner real e ensaiar fala/stems. Pesquisa pode ocorrer em paralelo; implementação depende de jobs/publicação e artefatos aprovados. | Manifesto real, adaptador, corpus autorizado, configuração e relatórios de qualidade/tempo/RAM; falhas e fallback identificados. |
| Build e distribuição / `pyproject.toml`, locks, CI, build e avisos | Corrigir empacotamento/entrypoints, fixar versões, SBOM e instalação limpa; preparar em paralelo, publicar somente após gates funcionais/perceptivos aplicáveis. | Artefato testado, inventário, checksums, log de instalação/upgrade/remoção; release permanece não publicada até autorização. |

**Prompts prontos:**

**Integrador:** “Leia este plano e o status real do checkout em J. Congele HEAD/diffs/donos e classifique cada candidato como integrado, em revisão ou bloqueado. Não misture stems/infra concorrentes com correções de timeline. Publique contratos e execute os gates na ordem G0–G5; aceite apenas evidência reproduzível.”

**DSP/I/O:** “Assuma somente audio_io/render/profile/jobs após passagem do integrador. Preserve PCM16 bit-exato e SampleSpan global. Reproduza cancelamento/fonte alterada na publicação, extraia o contrato comum e avance streaming sem reinicializar estado na prévia. Entregue testes RED/GREEN, RAM/tempo e limites; não edite Studio nem baixe modelos.”

**Studio/timeline:** “Assuma studio/timeline/waveform/spectral sem outro editor simultâneo. Revise a LRU pendente e prove zero releituras em vista idêntica dentro da quota, min/max exatos e descarte de callbacks antigos. Preserve frames/canais/revisão entre camadas e A/B. Entregue regressões, smoke Tk, QA visual/teclado e benchmark; não altere DSP/modelos.”

**AppSec/QA:** “Audite a fronteira JSON/WAV/modelos/caminhos e publicação. Separe defeito reproduzido, achado estático e hipótese. Teste JSON acima de 16 MiB/profundidade 32, UNC/device paths sem acesso implícito, disco cheio, links, cancelamento e logs. Não rode artefatos não confiáveis na máquina principal. Entregue achados com linhas, reprodução, severidade e reteste; não aceite sua própria correção sem revisor.”

**IA/avaliação:** “Trate os manifestos 0/1/3/4 como fictícios e não instaláveis. Documente proveniência, licenças, SHA real, taxa/shape/contexto/estado/delay e runner específico; aquisição exige autorização. Compare fala e dois stems em corpus autorizado, com ganho alinhado e vazamento após remix. Não use bypass como resultado de IA. Entregue evidência técnica e auditiva e recomendações limitadas aos ensaios.”

**Build/distribuição:** “Assuma apenas empacotamento/locks/CI/build/avisos. Preserve extras opcionais e modo offline clássico. Instale o wheel e execute entrypoints fora do repositório em Windows limpo; confira assets/Tk/FFmpeg. Fixe ações/dependências, gere SBOM e checksums e teste atualização/remoção sem apagar mídia. Entregue artefato e logs; não publique.”

**Sequência e paralelismo:**

1. **G0 — Estado confiável:** integrador inventaria; QA prepara fixtures; Studio revisa LRU. Nenhum novo consumidor de contrato entra antes da aceitação.
2. **G1 — Segurança e publicação:** DSP define publicação/identidade/jobs; AppSec prepara testes e corrige schema sob propriedade; Studio testa integração contra contrato estabilizado.
3. **G2 — Escala clássica:** DSP implementa streaming; Studio mede visualização; QA executa falhas/assíncrono. Build pode ocupar um slot liberado e preparar pacote clássico.
4. **G3 — IA real:** IA ocupa slot após liberação de DSP/UI; QA revisa artefato e corpus; integrador aceita fala e stems separadamente. Diagnóstico/declip e pesquisa musical podem anteceder inferência real sem alegar entrega P5.
5. **G4 — Beta clássico:** build em máquina limpa, segurança e testes de usuário. IA só é incluída se passou G3; beta clássico não depende de promessas de modelos.
6. **G5 — Dois stems utilizáveis:** runner real + ensaio perceptivo + exportação alinhada e recursos limitados. Publicação e mudanças de escopo exigem decisão explícita do usuário.

## 5. Protocolo de Análise e Reanálise (Quality Gates)

**Análise — primeira passada, por tarefa:**

- [ ] Conferir requisito, dono, base do diff e teste que falhava antes; separar alteração preexistente e nova.
- [ ] Validar intervalos `[início,fim)`, canal, taxa, FFT/estado, ausência de NaN/Inf e conversão PCM explícita.
- [ ] Revisar entradas, limites, paths, subprocessos, temporários, publicação/rollback, modelo e dados privados no diff/log.
- [ ] Rodar teste específico e famílias afetadas. Revisor diferente do autor relata bloqueadores com arquivo/linha, reprodução, impacto e correção esperada.
- [ ] Atualização de contrato requer consumidor real e teste de compatibilidade; abstração sem consumidor é rejeitada.

**Reanálise — integração:**

- [ ] Rodar `rtk proxy python -m unittest discover -s tests -v` e `rtk proxy python test_audio.py` no commit/candidato exato; salvar stdout/stderr, versões, duração e hardware.
- [ ] Executar CLI e Studio com mesmo pedido; comparar saída PCM quantizada e metadados. Testar fonte/revisão/seleção mudando em cada fronteira entre worker e callback, inclusive resultado concluído ainda na fila Tk.
- [ ] Injetar falha antes/durante/depois de escrita e hash, cancelamento durante inferência, disco cheio e destino ocupado. Nenhum job antigo aparece atual; falha não move histórico nem deixa saída parcial como sucesso.
- [ ] Abrir projeto legado e novo, relink com hash certo/errado, renomear/excluir/undo/redo, nova edição após undo, navegação sem revisão e reinício com fonte ausente. Arquivo desconhecido/malformado não causa acesso de rede nem alteração do original.
- [ ] Repetir medição de arquivo de 60 min em SSD e PC declarados, sem misturar tracing com tempo de uso. Registrar cold/warm/pan, pelo menos 30 interações para p95, RAM do processo e memória atribuída ao cache. Ensaiar antífase, impulso, silêncio, arquivo curto e zoom extremo.
- [ ] Revisar pacote instalado fora do checkout, dependências, SBOM, licenças e superfície de logs. Auditoria de dependências usa base datada; alerta sem análise de alcance não é prova de exploração.

**Definition of Done por fase:**

| Dimensão | Gate obrigatório |
|---|---|
| Integridade | Split PCM16 bit-exato; SHA original preservado; zero sobrescritas do original ou destino existente. |
| Render/seleção | Prévia/exportação concordam para pedido idêntico; identidade da STFT dentro de erro máximo `1e-5` na escala normalizada definida pelo teste; tratado+resíduo reconstruem a fonte antes da quantização; mesmo intervalo e mapa de canais. |
| Histórico | Um comando completo gera revisão; zoom/pan/seleção não geram; nova edição invalida redo; salvar/reabrir mantém revisão ativa, IDs e metadados; não se promete persistir undo. |
| Assíncrono | Testes determinísticos com barreiras/eventos cobrem fonte/revisão/seleção antigas, cancelamento e retomada; nenhum resultado antigo substitui o atual. |
| Performance | Metas originais: painel inicial até 2 s, zoom quente p95 até 150 ms e RAM adicional da visualização até 512 MiB em WAV de 1 h/48 kHz estéreo no PC/SSD declarado. Full overview pode preencher em background com estado explícito; metas de render/IA são aprovadas a partir do benchmark antes de release, não inferidas dessas metas da UI. |
| Robustez/segurança | Limites de JSON/recursos testados; sem rede/download implícito; publicação e rollback comuns aos backends; zero achados críticos/altos abertos no escopo. Riscos residuais menores têm responsável, reprodução e decisão registrada. |
| Qualidade de áudio | Avaliação cega e volume alinhado. Música: piloto mínimo de 20 trechos autorizados e três ouvintes, conjunto de ajuste separado; métricas de vazamento/artefatos e pior decil. Não declarar superioridade geral com esse piloto. Fala: naturalidade, inteligibilidade, ruído e consoantes avaliados separadamente; margem de aceitação pré-registrada antes de ajustar o modelo. |
| Distribuição/dados | Instalação limpa e entrypoints funcionais; modo offline clássico; checksum/SBOM/avisos; corpus/logs sem mídia privada no Git; política de temporários/diagnóstico comprovada. |
| Evidência | Commit e comandos exatos, logs, fixtures autorizadas, resultados, limitações e revisão cruzada registrados. O integrador aceita a tarefa; relatório do autor sozinho não aprova o gate. |

Qualquer falha bloqueia somente a fase dependente: corrigir, repetir o teste de regressão e os checks afetados, e reexecutar a integração quando mudar contrato/código compartilhado. Sem “aprovação por maioria” entre agentes e sem declarar uma etapa concluída por falta de tempo.

Referência de hardening adaptada ao contexto de arquivos locais: [OWASP File Upload Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html). As recomendações acima são desenho e tarefas verificáveis, não certificação de segurança ou conformidade legal.
