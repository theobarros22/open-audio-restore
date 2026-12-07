# open-audio-restore | Handoff de continuação

Atue como integrador do open-audio-restore e coordene os agentes. Continue o trabalho em andamento usando a seção 6 do plano, revisada após a investigação estática do WavePad.

## Ponto de partida

- Checkout Windows: J:\PROJETOS\open-audio-restore
- Repositório: https://github.com/theobarros22/open-audio-restore
- Plano: [2026-12-07-open-audio-restore.md](2026-12-07-open-audio-restore.md)
- Branch de trabalho observada em J: feat/p1-chunked-wav-split
- Commits encontrados nesta branch: 0816f1b (leitura PCM16 por blocos e split L/R) e 552c087 (espectrograma com cache, zoom e pan).
- P2 estava em curso em studio.py, audio.py, oar/__init__.py, oar/profile.py, oar/project.py, oar/render.py e nos testes associados. Confira HEAD, status, os commits mais recentes e o estado real da suíte. Preserve alterações já feitas. Em um clone que só tem main, recupere o estado de trabalho do checkout em J antes de repetir tarefas.

## Execução

1. Reuse a leitura em blocos, o cache de espectrograma, SampleSpan e as transformações frame/pixel. Leia P1, P2 e o complemento WavePad. Rode rtk proxy python test_audio.py e os testes existentes da branch. Documente falhas anteriores à sua mudança.
2. Termine e revise primeiro o P2 em curso. Preserve o contrato do projeto, da seleção e do render. Valide o formato de saída, o cancelamento e a equivalência de prévia e exportação para o mesmo pedido. Faça uma entrega pequena por revisão.
3. Implemente a visão geral de min/max por canal sobre o leitor por blocos. Conecte zoom na seleção, clique para navegar, detalhe com waveform e espectrograma e cursor comum. Reuse o zoom e pan já existentes. Resultados atrasados não podem sobrescrever a fonte ou a seleção ativa.
4. Integre marcadores e regiões no projeto. Modele IDs estáveis e limites em frames. Use a mesma região para seleção, escuta, A/B e exportação. Teste reabertura e migração de projetos sem essas listas.
5. Acrescente o histórico não destrutivo. Um comando completo gera uma revisão. Zoom e navegação não geram revisão. Undo e redo operam sobre edições; criar uma nova edição depois de undo invalida redo. Um render só é mostrado como atual se ainda corresponder à revisão ativa. Use a política de persistência definida no plano.

## Delegação

- **Núcleo/integração:** responsável pelos contratos de buffer, viewport, região, projeto e render; revise o P2 que já está em andamento.
- **Studio:** único responsável por editar studio.py durante a integração da visão geral e das ações de região. Combine o ponto de passagem com quem está no P2.
- **Testes e revisão:** prepare fixtures e testes puros em paralelo. Depois rode a suíte integrada e valide as mudanças de versão, de fonte e de seleção durante operação assíncrona. Relate achados com arquivo, linha e reprodução.
- **Integrador:** defina donos dos arquivos, aceite o P2 existente antes de empilhar desenvolvimento dependente e coordene a revisão cruzada.

## Aceite

- O split continua bit-exato, com leituras limitadas por bloco. O hash do WAV original é preservado.
- Visão geral e detalhe preservam seleção em frames em pan, zoom, seleção e troca de camada. Um pico de uma amostra é visível; dois canais em antífase são tratados por canal.
- Regiões sobrevivem a salvar/reabrir. Prévia e WAV exportado usam os mesmos limites e canais. Render cancelado ou de revisão antiga não substitui o resultado atual.
- Desfazer/refazer funciona em renomear ou excluir região e nas operações de edição. Projeto legado abre e uma nova edição invalida o redo. Navegação e zoom não alteram o histórico.
- Teste falhas de arquivo e retomada. Salve logs e WAVs sintéticos em test-output/ na unidade J. Registre branch, commit, comandos, limites e resultados. Cada commit cobre uma mudança verificável.

Use a investigação do WavePad como referência de fluxo. O binário, os dumps e as imagens ficam na bancada local. A implementação usa os contratos e o layout do open-audio-restore.
