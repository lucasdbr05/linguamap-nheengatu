# Entregas do Projeto Final — RNAP/UnB 2026

Este diretório contém os dois relatórios solicitados:

- `artigo/main.tex`: artigo no formato IEEE Conference, em duas colunas;
- `artigo/main.pdf`: artigo compilado, com 6 páginas em tamanho Letter;
- `artigo/resultados.tex`: macros com os resultados consolidados;
- `relatorio_uso_ia/main.tex`: fonte do relatório sobre o uso de IA;
- `relatorio_uso_ia/main.pdf`: relatório compilado, com 2 páginas A4.

Repositório público da implementação:
<https://github.com/lucasdbr05/linguamap-nheengatu>.

O artigo incorpora baseline, ablação e confirmação em três sementes. A
confirmação mostra que o LoRA seletivo reduz custo e supera a base, mas não
alcança desempenho comparável ao LoRA aplicado nas 36 camadas.

## Antes da entrega

1. Preencha disciplina, professor e e-mail nos dois relatórios.
2. No relatório de IA, declare se houve outra ferramenta além do Codex.
3. Se possível, submeta os exemplos qualitativos à revisão de um falante.
4. Compile o relatório de IA e confira se ele ocupa duas páginas.
5. Procure campos ainda dependentes do autor:

   ```bash
   rg 'PREENCHER' ProjetoFinalRNAP_UnB2026
   ```

## Compilação do artigo

O PDF atual foi compilado com Tectonic 0.17.0 (XeTeX):

```bash
cd ProjetoFinalRNAP_UnB2026/artigo
tectonic -X compile main.tex
```

A fonte Liberation Serif, metricamente compatível com Times, foi usada porque
cobre os caracteres Nheengatu e IPA presentes na análise qualitativa. Em outro
ambiente, selecione XeLaTeX/Tectonic e garanta que as fontes Liberation estejam
instaladas. A compilação validada produz 6 páginas, sem caracteres ausentes,
referências indefinidas ou caixas horizontais fora da margem.

As referências foram escritas em formato ABNT, como exigido no enunciado,
embora as citações permaneçam numéricas para preservar a diagramação IEEE.
