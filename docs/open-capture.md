# Open Capture no fluxo do Studio

O Open Capture é uma ferramenta opcional para criar evidências visuais das alterações no Studio. A avaliação usou o código público da revisão `f87d1ba382c4ef95ecdeee55841304b72766ba5e`, versão 0.1.0, sob licença MIT. [Código e documentação](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/f87d1ba382c4ef95ecdeee55841304b72766ba5e/plugins/open-capture).

## Comparação das ferramentas

A imagem foi criada com duas capturas reais do Studio que exibem o mesmo WAV sintético. A imagem à esquerda mostra regiões salvas e a da direita, marcadores na linha do tempo.

![Comparação das abas de regiões e marcadores do Studio](assets/open-capture-studio-tools.png)

## Reprodução no Windows

São necessários Node.js 22 ou posterior, FFmpeg e ffprobe no PATH. O Open Capture foi obtido como checkout separado em `test-output/open-capture-evaluation`, sem instalação global. No teste, Node.js 24.21.0 e FFmpeg/ffprobe 9.0 foram detectados pelo comando `doctor`.

```powershell
git clone --filter=blob:none --no-checkout https://github.com/Shubhamsaboo/awesome-llm-apps.git test-output/open-capture-evaluation
git -C test-output/open-capture-evaluation sparse-checkout init --cone
git -C test-output/open-capture-evaluation sparse-checkout set plugins/open-capture
git -C test-output/open-capture-evaluation checkout f87d1ba382c4ef95ecdeee55841304b72766ba5e

$capture = "test-output/open-capture-evaluation/plugins/open-capture/src/cli/index.mjs"
$output = "test-output/open-capture-evaluation"
node $capture doctor --json
ffmpeg -i docs/assets/studio-regioes-pt.jpg -frames:v 1 "$output/regioes.png"
ffmpeg -i docs/assets/studio-marcadores-pt.jpg -frames:v 1 "$output/marcadores.png"
node $capture stitch "$output/regioes.png" "$output/marcadores.png" --before-label Regioes --after-label Marcadores -o "$output/ferramentas-studio.png" --json
```

O compositor gerou um PNG de 2522 × 950 pixels, revisado visualmente. As legendas foram informadas explicitamente para identificar duas ferramentas.

## Validação e limites

- A suíte do upstream executou 107 testes no Windows, com 105 aprovados e 2 falhas. O teste `getAdjacentMetadataPath maps video extensions to sibling .json` espera um caminho Unix. O teste `package.json exports ./cdp-recorder cleanly` tenta importar um caminho absoluto do Windows como URL ESM e recebe `ERR_UNSUPPORTED_ESM_URL_SCHEME`. O registro completo local está em `test-output/open-capture-evaluation/tests.log`.
- A comparação de imagens e a verificação `doctor` foram executadas neste computador. O diagnóstico identificou `gdigrab`, mas não foi realizada gravação nativa de uma janela nesta avaliação.
- O código do upstream indica que o backend `gdigrab` no Windows não captura automaticamente o áudio do sistema. A validação de áudio exige um fluxo específico.
- As capturas usadas aqui contêm somente a janela do Studio e áudio sintético. Antes de publicar novas gravações, revise os quadros para remover dados pessoais e informações de outras janelas.
- O fluxo é opcional para colaboradores e não adiciona Node.js, captura de tela ou dependências ao instalador do Studio.
