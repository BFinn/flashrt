# sw135: Qwen4-35B-A3B decode: MTP, the fused hc mix, a profile (2026-12-05)

Same model, box and prompt ids as `2026-12-05-sw134-qwen4-first-light` (UD-IQ4_XS; wikitext ids from
llama.cpp's tokenizer, `$BENCH/sw134/wiki.ids.txt`). Every run in its own short window (lib.sh's
`take_gpu`, the live server stopped and restarted). Commands are in `sw135.sh`.

All decode rows: `fr_bench --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8`,
greedy. KLD rows: `fr_kld --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096`
against sw134's llama.cpp FP16-KV base (llama.cpp's own spread on this model: 0.0147-0.0177).

## MTP (before the fused hc, flashrt 713faed + the head-bits flag)

| Arm | Decode tok/s (3 windows) | Tokens per round | Draft / verify ms per round | Log |
|---|---|---:|---|---|
| no MTP | 144.0 / 144.6 / 144.5 | | | sw134 `fr-decode-2k.log` |
| spec 2, head experts Q2_0 | 185.2 / 193.6 / 194.5 | 1.879 | 1.53 / 8.05 | `fr-mtp2-2k.log` |
| spec 3, Q2_0 | 162.2 / 170.2 / 167.9 | 1.906 | 2.25 / 8.86 | `fr-mtp3-2k.log` |
| spec 4, Q2_0 | 153.4 / 142.5 / 139.0 | 1.930 | 2.97 / 10.01 | `fr-mtp4-2k.log` |
| spec 2, Q4_0 | 189.5 / 200.5 / 202.3 | 1.954 | 1.56 / 8.09 | `fr-mtp2-b4-2k.log` |
| spec 2, Q8_0 | 199.3 / 202.3 / 203.9 | 2.016 | 1.60 / 8.13 | `fr-mtp2-b8-2k.log` |

- Greedy outputs equal the no-MTP run's (the token lists in the logs).
- On this text the third draft is accepted 3% of the time: spec 2 is best. Q8_0 head experts (875
  MiB) win over Q2_0 (275 MiB) despite fewer cache slots; `--mtp-bits 0` (the new default) picks Q8_0
  for a non-Q2_0 target.

## The hc mix

Qwen4-35B-A3B's hc weights are Q8_0 (down, inject) and Q6_K (up); the fused decode kernels read
BF16 or Q8P, so the mix first ran its generic path.

| Arm | Decode tok/s | KLD | Same top | Log (decode, KLD) |
|---|---|---:|---:|---|
| generic path (GGUF types) | 144.0-144.6 | 0.015408 | 95.02% | sw134 / `fr-kld-fast-noconv.log` |
| generic, inject converted to BF16 only | | 0.016530 | 94.91% | `fr-kld-fast-injbf.log` |
| fused, converted at load: down Q8P, inject BF16, up Q8P | 162.3-162.9 | 0.018812 | 95.08% | `fr-decode-2k-hc.log`, `fr-kld-fast-hc.log` |
| fused, converted: up BF16 instead | 154.8-158.4 | 0.018511 | 94.73% | `fr-decode-2k-hcbf.log`, `fr-kld-fast-hcbf.log` |
| fused, converted: inject Q8P (exact) | 156.5-157.2 | 0.018751 | 95.19% | `fr-decode-2k-hcq.log`, `fr-kld-fast-hcq.log` |
| **fused on the GGUF's own Q8_0/Q6_K (af3a96a)** | **152.6-153.4** | **0.016944** | 94.70% | `fr-decode-2k-hcn2.log`, `fr-kld-fast-hcn2.log` |
| fused native, byte loads (first version) | 149.3-151.8 | 0.016944 | 94.70% | `fr-decode-2k-hcn.log`, `fr-kld-fast-hcn.log` |

- The converted variants' prefill also moved (prefill path KLD 0.018870, `fr-kld-prefill-hcq.log`,
  against sw134's 0.016841): the converted weights take hc's BF16 prefill path.
- `tests/test_hc_decode` checks the fused kernels at this shape (4 x 2048, rank 256) against double
  precision on the same weights: ~1e-7. So the KLD steps are the weights' rounding (Q6_K up through
  Q8P or BF16) and the activations: the fused kernels multiply in fp32 where llama.cpp and the
  generic path quantize activations to Q8_1, which is why the exact fused path sits 0.0015 above the
  generic one against llama.cpp's base.
- Kept: the native fused path (exact weights, inside the band). Rejected: conversion at load.

**MTP with the native fused hc** (spec 2, Q8_0 head, af3a96a): 211.6 / 194.3 / 215.6 tok/s, 1.974
tokens per round, draft 1.58 ms and verify 7.72 ms per round (`fr-mtp2-2k-af3.log`).

**Verify windows** (`fr_kld ... --window 3`: random rejected tails, every rewind path):
KLD 0.016944, the same as the plain decode run to the last digit (`fr-kld-win3.log`).

## Profile (before the fused hc)

`nsys profile --cuda-graph-trace=node`, 64 decode tokens at 2K, no MTP (`prof.log`,
`prof-kernels.csv`): 403.9 ms of kernels, 1,851 kernels per token. The largest shares: Q8_0 mat-vecs
24.7% (371 per token, 4.2 us each: hc down/inject, shared experts, attention), Q5_K 10.7% (the GDN
qkv/gate), the routed gate/up 8.3% (13.1 us per layer), Q8_1 quantization 7.4% (443 per token), the
Q6_K LM head 7.3% (460 us, 865 GB/s), hc up 5.7%, routed down 4.9%. Most kernels are 1-4 us: the
step is launch- and latency-bound, not bandwidth-bound (about 2.5 GB read per token, 38% of the
5080's bandwidth at 144 tok/s).
