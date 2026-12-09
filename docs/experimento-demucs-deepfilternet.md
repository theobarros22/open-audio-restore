# Experimento local com Demucs e DeepFilterNet

Em 8 de dezembro de 2026 foi criado um ambiente Python 3.11 isolado em `test-output/ai-engines/venv` para avaliar os pacotes em Windows x64 com CPU. Foram instalados PyTorch 2.2.2 CPU, torchaudio 2.2.2 CPU, Demucs 4.0.1, DeepFilterNet 0.5.6 e SoundFile 0.14.0.

- **DeepFilterNet:** o modelo foi executado em um sinal sintético mono de 2 segundos a 48 kHz. Entrada e saída tiveram 96.000 amostras e a saída foi finita. Registro em `test-output/ai-engines/deepfilter-test.log`.
- **Demucs:** `htdemucs` processou um WAV sintético estéreo de 10 segundos a 48 kHz. A primeira execução falhou ao salvar por falta de backend de áudio. Depois da instalação do SoundFile, a execução gerou `vocals.wav` e `no_vocals.wav`, ambos estéreo, a 44,1 kHz e com 441.000 frames. Registros em `test-output/ai-engines/demucs-test.log` e `demucs-retry.log`.

Os resultados validam apenas execução e formato das amostras sintéticas. Não validam qualidade perceptiva, sincronização após conversão para a taxa original ou integração no Studio. O adaptador de stems local executa o modelo por canal e requer revisão para que o Demucs receba os dois canais juntos. A distribuição atual do Studio usa Python 3.13 e não inclui PyTorch. O pacote DeepFilterLib 0.5.6 testado possui distribuição Windows para Python 3.11.

## Continuação — executores locais

Foi acrescentada ao adaptador local de stems uma opção de executor conjunto para canais. Os testes de regressão validaram canais em antífase, rejeição de canal ausente e o comportamento anterior. Em seguida, um executor Demucs carregou o checkpoint local `955717e8-8726e21a.th` após conferir seu SHA-256 e processou um WAV estéreo sintético de um segundo a 44,1 kHz. Os arquivos vocal e acompanhamento tiveram os mesmos dois canais e 44.100 frames. Uma conferência independente encontrou erro máximo de soma igual a zero unidades PCM e confirmou o formato. O próprio script de teste terminou com erro ao tentar imprimir um campo inexistente após suas verificações de formato e integridade. Registro em `test-output/ai-engines/demucs-adapter-test.log`.

O executor DeepFilterNet3 verificou os hashes de configuração e checkpoint locais antes da inferência. Um teste direto com sinal sintético de 48.000 amostras a 48 kHz produziu 48.000 amostras finitas. O teste pelo adaptador de voz gerou WAVs tratado e de resíduo, ambos mono a 48 kHz com 48.000 frames, e preservou o SHA-256 do original. Registros em `test-output/ai-engines/deepfilter-adapter-test.log` e `test-output/ai-engines/deepfilter-voice-test.log`.

Os novos executores e testes permanecem no checkout local em andamento. Ainda são necessários a integração com o Studio, tratamento de taxas diferentes, execução pelo instalador e avaliação auditiva. O ambiente de teste precisa de Python 3.11 e dependências opcionais. O teste anterior deixou o cache padrão do DeepFilterNet em `C:\Users\theob\AppData\Local\DeepFilterNet`; uma cópia foi criada em `test-output/ai-engines/deepfilter-model` na unidade J, e o cache original foi preservado.

### Conversão de taxa experimental

O adaptador de stems permite habilitar explicitamente a conversão com `StemsConfig(allow_resample=True)` para executores conjuntos. O Demucs usa `scipy.signal.resample_poly` para converter a entrada à taxa de 44,1 kHz do modelo e retornar à taxa original, preservando a quantidade de frames. A estimativa de memória considera a ampliação antes da inferência.

O teste sintético da conversão de 48 kHz para 44,1 kHz e de volta preservou a duração, a posição do impulso e a polaridade entre canais. Em seguida, o Demucs real processou um WAV estéreo sintético de 48 kHz e um segundo pelo adaptador. Vocal e acompanhamento foram exportados em estéreo a 48 kHz com 48.000 frames cada, o SHA-256 da entrada permaneceu igual e o erro máximo de soma reportado foi zero. Registro local em `test-output/ai-engines/demucs-48k-test.log`. A conversão ainda precisa de avaliação auditiva e integração no Studio.

A suíte completa anterior à alteração de taxa executou 176 testes com sucesso no checkout local. Após a mudança de taxa, os testes direcionados de stems e de reamostragem passaram; a suíte completa ainda não foi repetida para essa alteração.

### Processo isolado para futura integração

A branch experimental acrescenta um ponto de entrada para executar Demucs ou DeepFilterNet em um processo Python separado e um controlador que verifica formato e integridade dos WAVs, detecta alteração da fonte e permite cancelar o processo. Um teste do worker DeepFilterNet com modelo real processou o intervalo de frames [1200, 24000) de um WAV sintético mono a 48 kHz e gerou `treated.wav` e `residual.wav`, cada um com 22.800 frames; log local: `test-output/ai-engines/worker-deepfilter.log`. Isso não é uma validação de qualidade auditiva.

Nesta etapa, `python -m unittest discover -s tests` executou 178 testes, com 2 pulados e nenhum erro. O worker ainda não está conectado aos menus do Studio e não faz parte do instalador; não há validação de instalação limpa nesta etapa. A seleção, as revisões e a publicação final dos arquivos ainda precisam ser integradas e testadas antes de liberar esta funcionalidade.

Os pesos do Demucs não são incluídos no repositório ou no instalador: o autor informou que os pesos não estão cobertos pela licença MIT do código e que os modelos referidos eram disponibilizados para fins científicos ([esclarecimento do autor](https://github.com/facebookresearch/demucs/issues/327)); a aplicação dessa declaração ao checkpoint mais recente precisa ser esclarecida antes da redistribuição. O teste do DeepFilterNet usa um modelo local verificado; a licença e os avisos de terceiros devem ser conferidos antes de qualquer distribuição do pacote.
