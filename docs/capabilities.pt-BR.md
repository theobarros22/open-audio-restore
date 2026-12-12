# Capacidades do open-audio-restore

[English](capabilities.en.md) · [Português](capabilities.pt-BR.md) · [简体中文](capabilities.zh-CN.md) · [README do repositório](../README.md)

O open-audio-restore é uma ferramenta local para Windows que ajuda a limpar gravações e analisar áudio por canal. O projeto está em desenvolvimento: as funcionalidades abaixo são separadas dos objetivos que ainda exigem implementação ou validação.

## Já disponível

- Abrir WAV PCM16 mono ou estéreo, com leitura em blocos e split L/R bit-exato pela linha de comando.
- Abrir WAV PCM24/PCM32 (sem FFmpeg) e WAV float, FLAC, MP3, M4A/AAC, Ogg/Opus e AIFF (com FFmpeg) por meio de uma cópia de trabalho PCM 16 bits em cache; o original não é alterado.
- Navegar pelo espectrograma por canal e pela visão geral e detalhe de waveform, com zoom, pan e seleção em frames.
- Aprender perfil de ruído por canal, aplicar redução e máscara espectral localizada, comparar o mesmo trecho e ouvir o resíduo (`original − tratado`).
- Criar, selecionar, renomear e excluir regiões e marcadores; salvar e reabrir projetos `.oar.json`. O histórico não destrutivo oferece desfazer/refazer durante a sessão.
- Exportar WAV para um novo destino sem sobrescrever o original. O projeto salva a revisão ativa, mas não persiste a pilha de desfazer entre sessões.
- Usar a CLI para espectrogramas, separação de canais e redução de ruído por perfil. O comando de espectrograma requer FFmpeg no PATH.

O processamento clássico funciona localmente. As leituras são limitadas por bloco, mas o render atual ainda pode acumular o intervalo solicitado em memória. O desempenho depende do arquivo, da operação e do computador; consulte o [relatório de validação](continuation-validation.md).

## Em desenvolvimento ou avaliação

- **IA para fala:** existe uma fundação para manifestos, adaptadores e fallback clássico, mas os manifestos de desenvolvimento usam hashes ilustrativos. Pesos, licenças, inferência real e qualidade auditiva ainda precisam de validação antes de apresentar IA como recurso aprovado.
- **Vocal e acompanhamento:** separação em dois stems, escuta isolada e remix são objetivos sujeitos a modelo verificável e ensaio técnico e perceptivo. Os experimentos descritos no [diário](experiments-log.md) não demonstram que o recurso esteja pronto no aplicativo.
- **Precisão e escala:** processamento e exportação em 24 bits/float (hoje a cópia de trabalho é 16 bits), bem como render e inferência com memória limitada ao longo de todo o processamento, exigem implementação e testes.
- **Sincronização multicâmera:** medir e corrigir drift entre gravadores ainda depende de ferramenta externa. O artigo sobre [captação Hollyland](gravacao-multicamera-hollyland.md) descreve um fluxo de análise e prevenção.
- **Distribuição:** build portátil, instalação em Windows limpo, inventário de dependências e release beta ainda exigem validação.

## Limites de restauração

Redução de ruído por perfil não garante eliminar reverberação, filtro pente ou clipping. Tampouco separa vozes já somadas. Sinal ausente ou severamente distorcido só pode ser estimado, sem garantia de recuperação fiel. O resultado deve ser escutado em contexto, incluindo o resíduo e as partes de fala mais frágeis.

## Como validar e colaborar

Execute `python -m unittest discover -s tests -v` e `python test_audio.py` na raiz. O projeto usa fixtures sintéticas, gravações autorizadas e avaliação de áudio; testes automatizados não substituem escuta. Antes de contribuir, consulte [CONTRIBUTING.md](../CONTRIBUTING.md), o [guia de arquitetura](COLABORACAO-ARQUITETURA.md) e o [plano de engenharia](superpowers/plans/2026-12-08-arquitetura-seguranca-orquestracao.md).
