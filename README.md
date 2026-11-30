# LinguaMap para Nheengatu

Pipeline reprodutivel para comparar o modelo-base Qwen3-4B, LoRA em todas as
camadas e LoRA seletivo nas camadas finais em traducao portugues -> Nheengatu.

O desenho experimental esta descrito em `PLAN.md`. O corpus vem do projeto
[NheengatuMT](https://github.com/fabriciocarraro/NheengatuMT) e preserva suas
divisoes oficiais, proveniencia e restricoes de licenca.

## Inicio rapido

Requisitos: Python 3.11 ou superior e `uv`.

```bash
uv sync --extra test
uv run linguamap-nheengatu prepare-data --output data/nheengatu_mt
uv run linguamap-nheengatu audit-data --data-dir data/nheengatu_mt
uv run pytest
```

As dependencias de GPU e treinamento sao instaladas separadamente:

```bash
uv sync --extra train --extra test
```

Dados baixados, checkpoints, execucoes e demais artefatos nao sao versionados.

## Corpus

O comando `prepare-data` baixa os cinco arquivos redistribuiveis do commit
fixado do NheengatuMT, valida SHA-256 e numero de registros e copia a declaracao
de proveniencia. A direcao usada pelo experimento e exclusivamente
`por_Latn -> yrl_Latn`.

## Desenvolvimento

Os testes unitarios do nucleo nao exigem PyTorch nem acesso a GPU. Testes de
integracao com Qwen3-4B serao marcados separadamente para execucao no ambiente
de treinamento.
