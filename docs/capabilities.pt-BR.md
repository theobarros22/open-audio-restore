# Capacidades do open-audio-restore

[English](capabilities.en.md) · [Português](capabilities.pt-BR.md) · [简体中文](capabilities.zh-CN.md) · [README do repositório](../README.md)

O open-audio-restore é uma ferramenta local para Windows que ajuda a limpar gravações, analisar o áudio por canal e recuperar a inteligibilidade da fala em materiais ruidosos. Esta página apresenta o que já funciona, as capacidades previstas e as áreas que ainda serão pesquisadas.

## Já disponível

- Abrir WAV PCM de 16 bits, mono ou estéreo, e gerar um espectrograma separado para cada canal.
- Selecionar na interface Windows um intervalo com apenas ruído, pelo espectrograma ou pelos campos de início e fim. Reduzir ruído de fundo relativamente estável com um perfil calculado por canal.
- Ouvir o áudio original e o tratado a partir do início de cada arquivo. Salvar um novo WAV, preservando o original, a taxa de amostragem e as contagens de canais e amostras.
- Exportar os canais esquerdo e direito como WAVs mono separados pela linha de comando, preservando todas as amostras PCM.
- Usar a CLI para gerar espectrogramas, separar canais e reduzir ruído por perfil.

## Previsto para o fluxo completo de restauração

### Analisar e editar gravações

- Navegar pelo espectrograma de cada canal com zoom e deslocamento para localizar zumbido, chiado, assobios, estalos de boca e outras interferências. Relacionar o que aparece no gráfico à posição na gravação.
- Selecionar uma região de tempo e frequência e ajustar seu ganho com bordas suaves. Isso permite tratar um zumbido estreito ou assobio isolado, preservando as frequências fora da região selecionada.
- Ler gravações longas em blocos e manter em cache o espectrograma da área visível. Ampliar as entradas para PCM24, WAV float32 e FLAC conforme os testes de formato.
- Rotear canais de forma explícita, com divisão e troca L/R, escuta isolada e mixagem controlada para menos canais. Essas operações atuam sobre os canais que já foram gravados.

### Limpar e recuperar a voz

- Aprender e reutilizar um perfil de ruído com sua taxa de amostragem, disposição de canais e parâmetros de análise. Ajustar a intensidade da redução para equilibrar ruído residual e clareza da fala.
- Adicionar tratamento de voz por IA local, como opção para fundos variáveis, entre eles ventilador, ruído de ambiente e trânsito. Medir inteligibilidade, preservação de consoantes e artefatos antes de aprovar um modelo.
- Comparar o mesmo trecho antes e depois, com reprodução sincronizada e ajuste opcional de volume. Ouvir o sinal removido para perceber se respirações, sílabas ou outros sons desejados estão se perdendo.
- Salvar um projeto não destrutivo com seleções e parâmetros. Reabrir a sessão, revisar o resultado e exportar um WAV separado. Mostrar progresso e permitir cancelamento em processamentos longos.

### Separar voz de música

- Estimar duas faixas alinhadas a partir de uma gravação misturada, vocal e acompanhamento. Ouvir cada faixa isoladamente, silenciá-la, comparar os resultados e exportar as duas em WAV com a mesma duração.
- Medir quanto do acompanhamento vazou para o vocal e quanto da voz ficou no acompanhamento. Isso ajuda a preparar bases instrumentais e recuperar um vocal mais utilizável de uma mixagem existente.

## Aplicações

- **Podcasts, entrevistas e treinamentos:** reduzir ruído de fundo e melhorar a inteligibilidade da fala.
- **Cinema, vídeo e documentário:** limpar diálogos captados em locação, analisar microfones gravados em canais estéreo separados e tratar interferências pontuais.
- **Acervos e gravações pessoais:** recuperar inteligibilidade em material ruidoso, mantendo a gravação original para comparação.
- **Música e produção:** inspecionar problemas de frequência, rotear canais e preparar faixas de vocal ou acompanhamento.

## Pesquisa após os marcos planejados

Redução de reverberação, reparo de clipping, separação de pessoas falando ao mesmo tempo, quatro ou mais faixas musicais, plugins para DAWs e processamento em tempo real do áudio do sistema são linhas de pesquisa. Cada uma precisa de um benchmark próprio antes de ser lançada. A restauração pode melhorar o áudio que ainda está presente na gravação. Quando a fala ou algum detalhe do sinal foi apagado, sofreu clipping severo ou deixou de ser captado, qualquer reconstrução é uma estimativa.

## Como vamos validar os resultados

O projeto vai usar WAVs sintéticos e gravações autorizadas com referências conhecidas, escuta comparativa alinhada e medições de clareza, artefatos, vazamento entre fontes, memória e tempo de processamento. A primeira versão planejada prioriza o processamento local no Windows. As metas de qualidade se aplicam ao material, às versões dos modelos e ao hardware testados.
