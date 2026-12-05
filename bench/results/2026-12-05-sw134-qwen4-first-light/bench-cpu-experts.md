| model                          |       size |     params | backend    | ngl |  fa | ot                    |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------------- | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | CUDA       |  99 |   1 | ffn_.*_exps=CPU       |          pp2048 |       865.30 ± 12.28 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | CUDA       |  99 |   1 | ffn_.*_exps=CPU       |           tg128 |         53.68 ± 0.09 |

build: 8b8de44c (2316)
