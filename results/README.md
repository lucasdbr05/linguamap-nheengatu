# Resultados consolidados

Este diretório versiona somente resultados pequenos necessários para auditar
as tabelas do artigo. Os arquivos foram derivados dos artefatos gerados em
`runs/` pela implementação disponível em
<https://github.com/lucasdbr05/linguamap-nheengatu>.

Arquivos:

- `ablation_validation.csv`: grade completa de 25 pontos na validação;
- `confirmation_test.csv`: baseline e seis execuções da confirmação no teste;
- `confirmation_summary.json`: médias e desvios-padrão das três sementes;
- `data_audit.json`: contagens, comprimentos e verificação de vazamento.

A seleção foi feita por macro chrF++ e, em caso de empate, macro spBLEU. O
vencedor foi LoRA nas cinco camadas finais por quatro épocas. As assinaturas das
métricas foram `chrF2++` com `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no`
e spBLEU com `nrefs:1|case:mixed|eff:no|tok:flores200|smooth:exp`, SacreBLEU
2.6.0.

Não são versionados aqui checkpoints, estados do otimizador, logs, caches,
corpus ou predições contendo cópias das sentenças. Esses artefatos somam cerca
de 3,8 GB e permanecem no armazenamento persistente sob `runs/`.
