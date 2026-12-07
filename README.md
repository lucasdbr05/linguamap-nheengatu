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

## Resultados

Foram comparadas tres condicoes sob o mesmo modelo Qwen3-4B e a mesma
decodificacao deterministica:

- **Base:** Qwen3-4B quantizado em NF4, sem treinamento e sem adaptador;
- **LoRA 36:** adaptadores LoRA nos 36 blocos Transformer;
- **LoRA 5:** adaptadores somente nas cinco camadas finais, configuracao
  escolhida exclusivamente na validacao.

### Selecao na validacao

A ablacao avaliou 25 combinacoes: de uma a cinco camadas finais e de uma a
cinco epocas, sempre com a semente 13. O melhor ponto foi **LoRA 5 por quatro
epocas**, com macro chrF++ `17,7211` e macro spBLEU `5,0552`. A base obteve
`3,4233` e `0,1310`, respectivamente. Portanto, a configuracao seletiva foi
fixada antes da abertura do conjunto de teste.

### Confirmacao no teste

LoRA 36 e LoRA 5 foram treinados com as sementes 13, 42 e 101. A tabela mostra
media e desvio-padrao amostral; a base, por ser deterministica e nao treinada,
foi executada uma vez.

| Condicao | Camadas com LoRA | Parametros LoRA | Macro chrF++ | Macro spBLEU |
|---|---:|---:|---:|---:|
| Base | 0 | 0 | 3,5445 | 0,0970 |
| **LoRA 36** | 36 | 33.030.144 | **29,7002 +/- 1,8937** | **11,3507 +/- 1,8397** |
| LoRA 5 | 5 | 4.587.520 | 15,1586 +/- 1,1820 | 2,4897 +/- 0,5747 |

Comparacoes diretas:

- **LoRA 36 vs. base:** ganho absoluto de `26,1557` pontos de chrF++ e
  `11,2537` de spBLEU. O chrF++ ficou aproximadamente 8,38 vezes maior;
- **LoRA 5 vs. base:** ganho absoluto de `11,6141` pontos de chrF++ e `2,3927`
  de spBLEU. O chrF++ ficou aproximadamente 4,28 vezes maior;
- **LoRA 36 vs. LoRA 5:** o ajuste em todas as camadas manteve vantagem de
  `14,5416` pontos de chrF++ e `8,8610` de spBLEU;
- nao houve sobreposicao entre sementes: LoRA 36 variou de `27,7246` a
  `31,4995` chrF++, enquanto LoRA 5 variou de `13,8126` a `16,0275`.

### Resultados por dominio

As duas divisoes de teste foram avaliadas separadamente. Valores das condicoes
treinadas representam media e desvio-padrao entre sementes.

| Condicao | Constituicao chrF++ | Constituicao spBLEU | Fala chrF++ | Fala spBLEU |
|---|---:|---:|---:|---:|
| Base | 4,7529 | 0,1187 | 2,3361 | 0,0754 |
| **LoRA 36** | **24,3660 +/- 1,0615** | **6,3642 +/- 1,2445** | **35,0344 +/- 4,1291** | **16,3373 +/- 4,0085** |
| LoRA 5 | 14,2958 +/- 1,3858 | 1,8928 +/- 0,3928 | 16,0214 +/- 2,6618 | 3,0866 +/- 1,1966 |

LoRA 36 foi superior nos dois dominios. A diferenca para LoRA 5 foi de `10,0702`
pontos de chrF++ na constituicao e `19,0130` na fala. O maior ganho do LoRA 36
na fala indica que sua vantagem agregada nao resulta apenas do dominio juridico.

### Custo e compromisso entre eficiencia e qualidade

| Condicao | Parametros LoRA | Tempo medio por semente | Pico de memoria alocada |
|---|---:|---:|---:|
| LoRA 36 | 33.030.144 | 4,16 h | aproximadamente 5,66 GB |
| LoRA 5 | 4.587.520 | 2,48 h | aproximadamente 5,40 GB |

LoRA 5 usou **86,1% menos parametros treinaveis** e reduziu o tempo medio de
treinamento em **40,4%**, sendo aproximadamente 1,68 vez mais rapido. A reducao
de memoria foi pequena porque os pesos quantizados do Qwen3-4B e as ativacoes
continuam presentes nas duas condicoes.

Assim, LoRA 5 constitui um ponto intermediario eficiente: supera amplamente a
base com uma fracao dos parametros de LoRA 36. Entretanto, a hipotese de
desempenho comparavel nao foi confirmada. Quando a qualidade e prioritaria,
LoRA 36 foi a melhor condicao em todas as sementes, metricas e dominios.

Os dados completos para auditoria estao em:

- [grade de ablacao](results/ablation_validation.csv);
- [resultados por semente no teste](results/confirmation_test.csv);
- [resumo da confirmacao](results/confirmation_summary.json);
- [auditoria do corpus](results/data_audit.json);
- [artigo final](ProjetoFinalRNAP_UnB2026/artigo/main.pdf).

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
consolidados, pequenos e sem copias do corpus ficam em `results/`. 
