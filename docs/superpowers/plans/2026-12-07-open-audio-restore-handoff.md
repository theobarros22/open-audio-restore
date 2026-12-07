# open-audio-restore | Primeira etapa de implementação

Atue como integrador técnico do open-audio-restore e coordene os agentes do chat. Execute a primeira entrega do plano de engenharia. Valide a versão atual do motor de áudio e implemente a leitura de WAV por blocos no fluxo de separação L/R.

## Projeto e ponto de partida

- Checkout Windows: J:\PROJETOS\open-audio-restore
- Repositório: https://github.com/theobarros22/open-audio-restore
- Plano de engenharia local: J:\PROJETOS\open-audio-restore\docs\superpowers\plans\2026-12-07-open-audio-restore.md
- Plano versionado: [2026-12-07-open-audio-restore.md](2026-12-07-open-audio-restore.md)
- Branch principal: main
- HEAD verificado antes de publicar este handoff: bec4359331aa279e30d2f2083fe20f96a146d150
- Base do motor registrada no plano: 01110acf27b343bd622e46d69bf8e0323db33b5b. A revisão posterior bec4359 adicionou documentação em três idiomas. O commit que contém este handoff publica o plano e o prompt.

Leia primeiro as seções P0, P1 e Handoff do plano. Depois leia audio.py, studio.py, test_audio.py, README.md e as instruções do repositório. Confira HEAD, branch e estado do checkout antes de editar. Se o checkout avançou, verifique as mudanças relevantes e registre qual revisão serviu de base. Trabalhe em uma branch própria, com os arquivos de desenvolvimento e testes na unidade J. Preserve alterações locais do usuário.

## Escopo desta entrega

1. **Validar a versão de partida.** Rode rtk proxy python test_audio.py na raiz do projeto antes de editar. Registre revisão, comando, resultado e versões das ferramentas relevantes. Se encontrar falha anterior à mudança, isole a causa e registre a diferença entre falha preexistente e regressão nova.

2. **Criar o leitor WAV por blocos.** Cubra o formato já suportado pelo produto, WAV PCM de 16 bits mono ou estéreo. O leitor deve entregar blocos com tamanho máximo conhecido, aceitar o último bloco parcial e detectar se o arquivo tiver menos dados que o cabeçalho declara. Mantenha o contrato simples e reutilizável para leitura de intervalos no futuro. Preserve o PCM inteiro no fluxo de divisão.

3. **Integrar à CLI existente.** O comando python audio.py split entrada.wav canais deve usar o leitor por blocos e continuar gerando L.wav e R.wav mono. Preserve ordem de canais, taxa de amostragem, quantidade de frames e valores das amostras. Mantenha os comportamentos existentes de rejeição de entrada mono para split e proteção contra sobrescrita. Se a leitura ou a escrita falhar, o comando deve impedir que resultados parciais sejam apresentados como válidos e preservar arquivos preexistentes.

4. **Verificar a integração.** Execute testes específicos da nova leitura e repita a suíte completa. Os comandos spectrum e denoise e a abertura do Studio continuam sendo pontos de entrada a preservar. O marco desta rodada termina na leitura por blocos aplicada ao split. O espectrograma navegável e a migração do filtro entram nos próximos ciclos.

Use o Python e as ferramentas já disponíveis. Prefira a biblioteca padrão para o leitor WAV. Gere fixtures sintéticas e mantenha logs, WAVs de teste e outros artefatos locais em test-output/. Faça as alterações de código necessárias para a entrega e preserve os arquivos e o comportamento fora desse escopo.

## Delegação

- **Agente de baseline e testes:** reproduza a suíte atual, prepare fixtures e defina as asserções para integridade das amostras e leitura limitada por bloco. Entregue o log do baseline e o teste de regressão. Coordene com o integrador quais arquivos de teste você vai editar.
- **Agente de implementação:** depois de acertar o contrato do leitor com o integrador, implemente a leitura por blocos e a integração no comando split. Edite os arquivos de produção acordados e entregue o diff com os comandos de verificação.
- **Agente de revisão:** revise a implementação e rode uma verificação independente. Inspecione limite de memória, canais trocados, bloco final, WAV truncado, colisão de destino e falha depois de iniciar a escrita. Reporte achados com arquivo, linha, impacto e forma de reproduzir.
- **Integrador:** coordene a execução sem sobreposição de edição. A preparação dos testes e a inspeção inicial do código podem correr em paralelo. Integre a mudança depois de fechar o contrato. Resolva os achados e rode novamente os testes no estado final integrado.

## Critérios de aceite

- A suíte existente passa antes e depois da alteração, ou qualquer falha preexistente fica reproduzida e identificada.
- Uma fixture estéreo com valores distintos em L/R e tamanho que não seja múltiplo do bloco produz saídas mono idênticas às amostras esperadas, inclusive no primeiro e no último frame.
- A saída mantém a taxa e a quantidade de frames. Compare os bytes PCM ou os hashes dos dados PCM dos canais, pois cabeçalhos WAV diferentes podem representar as mesmas amostras.
- Um teste mede ou observa as leituras e demonstra que o split solicita no máximo o tamanho configurado por bloco. Use também um WAV sintético maior que vários blocos. Inclua a medição de memória, se disponível, sem substituir a verificação das leituras limitadas.
- Caminhos com espaços e caracteres Unicode funcionam. Entrada truncada, entrada inválida e destino existente produzem erro verificável. Se apenas um destino já existir, o teste confirma que ele é preservado.
- O SHA-256 do WAV original permanece igual após sucesso e falha.
- A revisão independente está concluída e os testes passam na versão integrada. Nenhum WAV, log privado ou binário de referência entra no commit.

## Entrega final

Salve o código e a evidência na unidade J. Faça um commit localizado na branch de trabalho com os arquivos desta entrega. Informe a branch, o commit, os arquivos alterados, os comandos executados e os resultados esperados e observados. Inclua o tamanho máximo de bloco testado, a prova de equivalência PCM e os caminhos dos relatórios. Esta entrega termina com a validação local pronta para revisão.

Comece agora pela inspeção do checkout e pelo baseline.
