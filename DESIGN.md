# Open Audio Restore Studio

## Direção visual

Uma bancada para revisar e restaurar áudio. A forma de onda e o espectrograma ocupam a área principal. As ferramentas ficam disponíveis junto ao sinal que elas alteram. A interface usa controles nativos e fontes locais.

![Studio com forma de onda e controles em inglês](docs/assets/studio-en.jpg)

[Ver a captura do espectrograma em chinês simplificado](docs/assets/studio-zh-CN.jpg). As capturas usam um WAV sintético.

## Layout

- **Cabeçalho:** identidade do produto, abertura de WAV e projeto, salvamento e exportação.
- **Editor:** camada, paleta e zoom vertical, visão geral do arquivo, navegação, régua de tempo e canais separados. A largura disponível define a resolução em pixels. Seleção e cursor permanecem em frames durante o redimensionamento.
- **Painel lateral:** Tratamento, Regiões e Marcadores. Quem trabalha com ruído ajusta o trecho, o perfil e a máscara sem perder contato visual com o sinal.
- **Rodapé:** reprodução original, tratada e residual, controle de loop e mensagens de status.

## Cor e tipografia

| Papel | Valor |
|---|---|
| Fundo da janela | `#101418` |
| Painel lateral | `#191f25` |
| Controle | `#222a32` |
| Borda de controle | `#36434e` |
| Texto principal | `#eef1f3` |
| Texto secundário | `#a9b7c2` |
| Ação principal e foco | `#f4bb72` |
| Sinal e seleção | Verde claro da família `#9ed3bd` |

Segoe UI nas ações e na leitura. Consolas na régua para manter os dígitos alinhados. Botões têm texto visível e foco próprio. Estados ativos, indisponíveis e de somente leitura são definidos explicitamente pelo tema.

## Movimento

Pan, zoom, cursor e seleção movem o que representa o áudio. Redimensionar atualiza o gráfico com um atraso curto para evitar recomputar a cada pixel. Interações fora da linha do tempo usam as transições nativas.

## Idiomas

O cabeçalho oferece Português, English e 简体中文. A escolha atualiza controles, abas e títulos de diálogos na sessão. Seleções e camadas usam valores internos estáveis, e nomes de arquivos, regiões e marcadores continuam como foram escritos. As mensagens técnicas do motor mantêm seu idioma de origem.

## Referências

- Sistema visual persistente e decisões documentadas. [DESIGN.md](https://github.com/google-labs-code/design.md)
- Hierarquia, escolha de estilo e revisão de consistência. [UI/UX Pro Max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill), [Frontend Design](https://github.com/anthropics/skills/tree/main/skills/frontend-design), [Impeccable](https://github.com/pbakaus/impeccable), [Hallmark](https://github.com/Nutlope/hallmark)
- Papéis semânticos de cor, foco e contraste. [Astryx](https://github.com/meta/astryx), [Leonardo](https://github.com/adobe/leonardo)
