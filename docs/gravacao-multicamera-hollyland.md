# Quatro vozes, três câmeras: como planejar e recuperar uma captação fragmentada

[Português](gravacao-multicamera-hollyland.md) · [English](recording-multicamera-hollyland.en.md) · [简体中文](recording-multicamera-hollyland.zh-CN.md)

![Ilustração de uma entrevista multicâmera com microfones sem fio e gravador de áudio.](assets/captacao-multicamera.webp)

Uma entrevista com quatro pessoas, três câmeras e microfones sem fio parece simples até o material chegar à edição. Se cada par de vozes foi enviado para uma câmera diferente, o editor recebe arquivos independentes que precisam ser identificados, alinhados e comparados antes de começar a limpeza.

Este guia adapta o cenário descrito no texto de referência: Sony à esquerda, Canon ao centro, iPhone à direita e quatro vozes distribuídas entre dois receptores. O fluxo abaixo considera microfones **Hollyland**, conforme a orientação para esta adaptação. O modelo exato dos equipamentos, suas configurações e as medições da gravação não foram informados; portanto, as hipóteses de drift, clipping e filtro pente devem ser verificadas nos arquivos reais.

O projeto [open-audio-restore](https://github.com/theobarros22/open-audio-restore) ajuda a inspecionar e tratar WAVs locais. A montagem multicâmera e o alinhamento entre gravadores continuam sendo tarefas do editor nesta etapa.

## 1. Desenhe o caminho do áudio antes de gravar

```mermaid
flowchart LR
  A[Pessoa 1] --> T1[Transmissor 1]
  B[Pessoa 2] --> T2[Transmissor 2]
  C[Pessoa 3] --> T3[Transmissor 3]
  D[Pessoa 4] --> T4[Transmissor 4]
  T1 --> R1[Receptor A]
  T2 --> R1
  T3 --> R2[Receptor B]
  T4 --> R2
  R1 --> S[Sony: arquivo A]
  R2 --> C2[Canon: arquivo B]
  I[iPhone: imagem e áudio guia] --> E[Edição multicâmera]
  S --> E
  C2 --> E
```

O diagrama ilustra um arranjo possível, não comprova quais entradas, modos e backups estavam ativos na gravação. Faça um mapa por take: pessoa, transmissor, receptor, câmera, canal, taxa e possível arquivo de backup. Identifique os cartões e mantenha os originais intactos.

Ter dois canais no arquivo **não garante duas vozes isoladas**. O resultado depende do modo do receptor, da entrada da câmera, do cabo e da configuração de gravação. Por exemplo, no LARK MAX, a Hollyland descreve um modo estéreo que distribui os dois transmissores entre L e R; o modo mono soma os sinais e a safety track usa uma cópia mais baixa da mistura. Isso é apenas um exemplo documentado, não uma identificação do modelo utilizado. [Hollyland: modos de áudio do LARK MAX](https://www.hollyland.com/support/faq/lark-max/audio-2)

**Teste de identificação:** grave dez segundos. Peça que cada participante fale sozinho e diga seu nome; escute cada canal separadamente no arquivo efetivamente gravado pela câmera. Se ambos os canais contêm a mesma mistura, o split gera duas cópias dessa mistura, não recupera as vozes individuais. Consulte as [diferenças entre os sistemas Hollyland](https://www.hollyland.com/en/wireless-microphone-comparison) e o manual do equipamento disponível para saber se há gravação interna, canal de segurança e controle de modos.

## 2. Entenda o que sincronizar — e meça o drift

![Ilustração conceitual de sinais em linhas do tempo separadas e conferência de alinhamento.](assets/sync-multitrack.webp)

*A imagem ilustra o problema: 47.998 Hz é um exemplo hipotético, não uma medição do equipamento. As afirmações “fase perfeita”, “zero drift”, “evita filtro pente” e “piso de ruído uniforme” não são garantias técnicas. Fontes separadas podem permanecer suficientemente alinhadas para um take; sincronizar uma referência não elimina diferenças acústicas nem garante coerência de fase ou sincronismo com câmeras independentes.*

Há três diferenças que podem coexistir:

1. **Deslocamento inicial:** um arquivo começa antes do outro; alinhar uma claquete ou palma corrige a posição inicial.
2. **Drift:** gravadores com relógios independentes podem avançar em ritmos ligeiramente diferentes; o erro muda ao longo do take.
3. **Atraso acústico e de cadeia:** a voz percorre distâncias diferentes até cada microfone; transmissores, receptores e entradas também podem introduzir atrasos diferentes.

O valor nominal de 48 kHz não demonstra que dois relógios tenham exatamente a mesma taxa física. Também não autoriza afirmar que uma câmera gravou a 47.998 Hz sem medição. Como **exemplo matemático**, uma diferença constante de 2 amostras por segundo acumularia 2.400 amostras em 20 minutos, cerca de 50 ms a 48 kHz. O valor real pode ser menor, maior ou variar; só o material revela o caso.

Na edição, alinhe um evento claro no início e compare outro perto do fim. Se o desvio final for praticamente igual ao inicial, um ajuste fixo pode bastar. Se crescer, registre os dois deslocamentos e aplique ajuste de duração/reamostragem na ferramenta de edição apropriada, testando pontos intermediários e o fim. Ruído, cortes e eventos acústicos ambíguos podem comprometer a medição; não trate correlação automática como verdade sem escuta e inspeção.

Timecode facilita identificar posições correspondentes, mas sua presença, isoladamente, não prova que os relógios de amostragem estejam fisicamente travados. Quando os equipamentos permitem sincronismo de clock apropriado, isso pode evitar drift entre dispositivos compatíveis; confirme as conexões concretas e teste no set. [Sound Devices: sincronização de gravadores](https://support.sounddevices.com/hc/en-us/articles/44141193080987-Syncing-the-788T-with-External-Video-and-Audio)

## 3. Vazamento entre lapelas e filtro pente

Quando uma pessoa fala, sua voz pode chegar também aos microfones das outras. Somar duas captações semelhantes com atraso relativo pode reforçar algumas frequências e atenuar outras, criando uma coloração oca. Isso pode ocorrer mesmo com um único gravador: a diferença de distância e as reflexões da sala já produzem atrasos acústicos. O drift pode modificar a relação temporal ao longo da gravação, mas não é pré-requisito para o efeito. [Shure: técnicas de microfonação](https://www.shure.com/damfiles/default/global/documents/publications/en/performance-production/microphone_techniques_for_recording_english.pdf-bb0469316afdb6118691d2f3f5e3ff01.pdf)

Na montagem:

- Priorize o microfone mais próximo da pessoa que está falando e reduza suavemente o ganho dos demais durante esse trecho, preservando transições naturais e reações relevantes.
- Ouça a soma em estéreo e em mono. Compare os trechos com os microfones isolados; evite somar por padrão quatro lapelas abertas no mesmo nível.
- Se ajustar atraso ou polaridade, avalie uma região representativa e volte a ouvir outros momentos. Inverter polaridade pode ajudar alguns casos, mas não corrige universalmente tempo de chegada ou reverberação.
- Ruído constante, eco da sala e filtro pente são problemas diferentes. Atenuar ruído por perfil não garante remoção de reverberação nem reparação de cancelamentos já impressos na mistura.

## 4. Protocolo prático no set

1. **Mapeie o equipamento real.** Confirme modelo Hollyland, conectores, modo mono/estéreo/safety, ligação a cada câmera, gravação interna disponível e duração. Não presuma que todas as versões oferecem os mesmos recursos.
2. **Separe vozes quando possível.** Prefira quatro faixas isoladas em um gravador multipista que aceite os sinais disponíveis, com cabeamento e compatibilidade conferidos. Um gravador comum evita a divergência entre relógios dessas faixas; ele não elimina atrasos dos microfones sem fio nem vazamento acústico.
3. **Ajuste e monitore.** Posicione os lapelas, confira atrito em roupas, fale no nível provável da entrevista e escute com fones a saída gravada. Evite saturação na cadeia; ajuste ganho do transmissor, receptor e câmera conforme os controles disponíveis.
4. **Faça prova de canais.** Grave a identificação individual, reproduza o arquivo da câmera e verifique L/R. Uma faixa de segurança só é útil se estiver realmente gravada e não tiver saturado em um estágio anterior.
5. **Marque início e fim.** Faça uma claquete/palma visível e audível, com consentimento e sem interromper momentos importantes. Em takes longos, sinais adicionais ajudam a avaliar drift. Grave áudio guia nas outras câmeras quando possível.
6. **Confirme backup.** Quando o modelo permitir gravação interna, confira se foi iniciada e depois reproduza uma amostra. A ausência dessa função ou de um arquivo válido não deve ser tratada como falha do editor.

Centralização, boas marcações e escuta preventiva reduzem risco de retrabalho. Não há garantia de arquivo perfeito: cabos, rádio, posição dos microfones, ambiente e operação continuam importando.

## 5. Recuperação usando o open-audio-restore

![Ilustração conceitual de uma interface de restauração de áudio.](assets/open-audio-restore.webp)

*A interface ilustrada é conceitual e seus trechos de código não são executáveis. A menção a “zero latency” não descreve uma garantia do aplicativo: o tempo depende do arquivo, do computador e da operação.*

### Antes de processar

1. Copie os originais para um local seguro e registre os nomes. Preserve os arquivos das câmeras e eventuais gravações dos transmissores.
2. No editor de vídeo, identifique cada voz/canal, alinhe o começo e confira o fim e pontos intermediários. Corrija o drift quando medido.
3. Prepare uma cópia WAV PCM16 mono ou estéreo quando a fonte estiver em outro formato. O leitor atual do projeto é restrito a esse formato; gravações internas de alguns equipamentos podem usar outra profundidade e exigem conversão externa. Mantenha a fonte original e documente a conversão.
4. Abra uma cópia no Studio. Em arquivo estéreo com duas vozes realmente separadas, o comando abaixo cria `L.wav` e `R.wav` em uma pasta nova, mantendo as amostras PCM16 de cada canal:

```powershell
python audio.py split entrada-estereo.wav canais
```

### Inspeção e redução cautelosa de ruído

No Studio, navegue pela visão geral e pelo detalhe; selecione uma faixa que contenha o ruído que se deseja modelar, ajuste **Redução (dB)** e clique em **Reduzir ruído**. O comando aprende o perfil e inicia o processamento. Ouça o trecho tratado e compare com a fonte. A máscara tempo-frequência serve para ajustes localizados, quando adequada ao problema.

Pela CLI, um exemplo para ruído entre 0,1 e 0,8 segundo é:

```powershell
python audio.py denoise entrada.wav limpa.wav --profile-start 0.1 --profile-end 0.8 --db 12 --residual residuo.wav
```

Os limites são exemplos, não valores universais: o trecho deve existir, ser longo o suficiente para o perfil e representar o ruído sem fala relevante. Um perfil contaminado por voz pode remover conteúdo desejado; não existe promessa de que o sistema detectará toda contaminação.

O processamento é local e o projeto oferece visualização por canal, split PCM16, perfil, máscara espectral, regiões, prévia e resíduo. **Ele não sincroniza automaticamente múltiplos gravadores, não recupera vozes isoladas de uma soma, nem garante eliminar eco, filtro pente ou clipping.** A inferência de fala e a separação em stems dependem de modelos e avaliações próprias; não trate manifestos de desenvolvimento como pesos aprovados.

### O resíduo como escuta crítica

O resíduo é `original − tratado`, calculado com o mesmo alinhamento do pedido. Ao ouvi-lo, procure consoantes, respirações, ambiência natural ou outras partes que deveriam permanecer. Se a fala estiver claramente audível no resíduo, reveja intensidade e perfil; uma pequena presença de fala não prova por si só que o resultado final esteja ruim. Compare também a saída final em volume semelhante e em contexto, pois nenhum medidor isolado substitui a escuta.

### Entrega e conferência

Exporte para um destino novo, confira taxa, canais e duração e ouça início, meio e fim. Mantenha WAV original, projeto e exportações identificados. Se uma gravação exigir alinhamento entre câmeras, faça a última conferência no editor de vídeo com imagem e áudio juntos.

## Estado e próximos passos

O projeto está em desenvolvimento. A LRU, a navegação, a segurança dos projetos e a publicação de render têm testes; os relatórios de integração registram o estado e seus limites. A medição recente de waveform em arquivo sintético de uma hora mostrou que **pan com deslocamentos distintos ainda pode exceder a meta de desempenho**. Os números de um benchmark anterior de espectrograma não provam que todas as interações do Studio tenham a mesma latência. Consulte o [relatório de validação](continuation-validation.md) e o [diário de experimentos](experiments-log.md) para resultados e pendências.

Melhorias possíveis incluem análise de alinhamento entre fontes, leitura e render com memória limitada, medição de vazamento, diagnósticos de antífase/clipping e modelos auditados para fala ou stems. Cada uma depende de implementação e testes; nenhuma deve ser apresentada como recurso já concluído apenas por constar do plano.
