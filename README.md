# LinguaMap para Nheengatu

Pipeline reprodutivel para comparar o modelo-base Qwen3-4B, LoRA em todas as
camadas e LoRA seletivo nas camadas finais em traducao portugues -> Nheengatu.

Repositorio publico da implementacao:
<https://github.com/lucasdbr05/linguamap-nheengatu>.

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

As dependencias de GPU e treinamento sao instaladas separadamente. Antes de
qualquer comando de GPU, configure os caches persistentes:

```bash
uv sync --extra train --extra test
source scripts/env.sh
uv run linguamap-nheengatu preflight --allow-download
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

## Experimentos

O fluxo completo e retomavel e usa uma tarefa independente em cada GPU:

```bash
source scripts/env.sh
uv run linguamap-nheengatu run-baseline --split validation
uv run linguamap-nheengatu run-ablation --gpus 0,1
uv run linguamap-nheengatu run-confirmation --gpus 0,1
uv run linguamap-nheengatu summarize
```

Para validar o caminho de treino antes da grade, execute um unico passo:

```bash
uv run linguamap-nheengatu train \
  --last-layers 1 --epochs 1 --seed 13 --max-steps 1 \
  --output-dir runs/smoke/last-1
```

Checkpoints, predicoes e metricas ficam em disco persistente sob `runs/` e
`checkpoints/`; esses diretorios nao sao versionados. Resultados tabulares
consolidados, pequenos e sem copias do corpus ficam em `results/`. Consulte
`PLAN.md` para o protocolo e as regras de selecao.
