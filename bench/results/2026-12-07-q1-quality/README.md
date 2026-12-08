# q1: Qwen3.8-Flash-Next at 2 bits on flashrt: quality against a 4-bit reference and the published numbers (2026-12-06/07)

Is the deployed setup (Qwen3.8-Flash-Next, ISTA-DASLab's GSQ-RCO **Q2_0** GGUF, 66.4 GB, on
flashrt with MTP spec 2) as good as the model? Three arms, same harnesses and settings:

| Arm | Weights | Engine |
|---|---|---|
| **flashrt** | GSQ-RCO Q2_0 (2.40 bpw on the transformer, 66.4 GB) | the live `flashrt-server` (16b40df, MTP spec 2), as deployed |
| **ref** | Unsloth UD-IQ4_XS (4-bit, 93 GB) | llama.cpp 17252c76, `-ngl 99 -ot ffn_.*_exps=CPU -fa on`, f16 KV |
| **q2llama** | the same Q2_0 file as flashrt | the same llama.cpp binary and flags as ref |

The original BF16 weights (354 GB) are not on the box, so IQ4_XS stands in for "the model". The
third arm separates what 2-bit weights cost from what flashrt's kernels cost.

Box: RTX 5080 16 GB, Ryzen 9 7900X, 64 GB DDR5. The 125B MoE does not fit the GPU at any of these
sizes; flashrt keeps 34-37% of the experts in VRAM and computes the rest on the CPU.

## Results

| | flashrt Q2_0 | q2llama Q2_0 | ref IQ4_XS | Published |
|---|---:|---:|---:|---|
| **AIME 2025** avg@4, thinking, 128K budget | **95.83** (115/120), pass@4 29/30 | | | Q2_0 96.67, BF16 100.00 (ISTA card) |
| **HumanEval+** (164) | **93.9** | | 95.7 | |
| **MBPP+** (378) | **77.5** | | 79.6 | |
| **GSM8K** (same first 200) | **98.0** | | 97.0 | |
| **BFCL** single-turn, 536 items | **65.3** | 65.9 | 78.7 | |
| **Wikitext-2 PPL** (2 x 8K) | 2.513 | 2.525 | 2.039 | |
| **KLD vs IQ4_XS** (mean / same top token) | 0.507 / 80.4% | 0.512 | (base) | |

Paired tests (same items, McNemar exact):

- **Coding and math: no significant difference from the 4-bit reference.** HumanEval+ 2 / 5 items
  right in one arm only (p = 0.45); MBPP+ 6 / 14 (p = 0.12); GSM8K 2 / 0 (p = 0.5).
- **Function calling: a real gap, and it is the 2-bit weights.** flashrt against ref: 35 / 107
  (p < 0.001), almost all in four categories. *parallel* (two or more calls in one turn: Q2_0 makes
  the first and stops), *parallel_multiple*, *irrelevance* and *live_irrelevance* (no tool fits:
  Q2_0 calls one anyway). flashrt against q2llama, the same weights on llama.cpp: 65.3 against
  65.9, 22 / 25 (p = 0.77), 69.6% of responses identical. Q2_0's PPL and KLD are the same on both
  engines too (2.513 / 2.525; 0.507 / 0.512), as the engine's KLD gate already showed (0.0085 against
  llama.cpp on this file).
- **Perplexity:** Q2_0 is 23-24% above IQ4_XS on raw wikitext on either engine, with a heavy tail
  (median KLD 0.08, p99 5.2). Two different quantizers of the same model; neither is BF16.

### AIME 2025 (`aime_eval.py`, `aime-long.sh`, `logs/aime-flashrt*.jsonl`)

Qwen's prompt suffix ("Please reason step by step, and put your final answer within \boxed{}"),
thinking on, the card's thinking sampling (temperature 1.0, top_p 0.95, top_k 20), 4 samples per
problem with seeds 1-4, through the live server.

- At a 32,768-token budget: 73.33%. 88 of the 89 answers that finished were right; 31 were cut
  before answering.
- The 31 again with the same seeds and 131,072 tokens: 27 right. All four still cut are problem
  I-14 (never finishes within 131K). The one wrong answer in the whole set is I-3 sample 2 (292,
  gold 16). **avg@4 95.83%** against ISTA's 96.67 for this file (the card does not state its budget
  or sample count).
- 3.0M tokens in 6.0 h: 139 tok/s over whole requests (mean 25K tokens, max 131K).

### Settings for the other suites (`flashrt-suite.sh`, `ref-suite.sh`, `q2-ref.sh`)

Greedy, thinking off, one request at a time, through each engine's OpenAI-compatible endpoint.

- EvalPlus HumanEval+ / MBPP+: EvalPlus's instruction prompt and sanitizer, scored by its evaluator.
- GSM8K: flashrt the first 500 (96.8%), ref the first 200; compared on the 200.
- BFCL v4 single-turn: 11 categories, up to 60 evenly spaced items each (536). flashrt's own
  harness and checker (`bench/bfcl_eval.py`), not BFCL's: scores are comparable between arms, not
  with the leaderboard.
- PPL / KLD: llama.cpp's `--kl-divergence-base` from IQ4_XS (8,192-token chunks, 2 chunks); flashrt
  scored with `fr_kld --fast --kv q8`, llama.cpp with `llama-perplexity --kl-divergence`.

## Speed in the same runs

| | flashrt Q2_0 | q2llama Q2_0 | ref IQ4_XS |
|---|---:|---:|---:|
| HumanEval+ seconds per task | **2.85** | | 13.16 |
| BFCL seconds per item | **1.96** | 11.54 | 11.21 |
| Decode tok/s, median (HumanEval+ / BFCL) | **152 / 125** | - / 11.8 | 25 / 24 |

These are llama.cpp with every routed expert on the CPU, which is what fits in 16 GB for both
files. Upstream llama.cpp's CPU Q2_0 path is slow (11.8 tok/s, below the larger IQ4_XS); for a
tuned llama.cpp baseline on this box see `bench/README.md` (33.4 tok/s at 1K, stock).

## Qwen4-35B-A3B on the same suites (2026-12-07, `q4-suite.sh`, `logs/q4-*`)

The same harnesses, settings, seeds and AIME budget (131,072 from the start), on Qwen4-35B-A3B
(Unsloth UD-IQ4_XS) through the same deployed flashrt build, MTP spec 2. The smaller model fits
better: 68.5% of its experts in VRAM, against 34-37% for Flash-Next. Paired against the flashrt
Flash-Next Q2_0 arm above (McNemar exact):

| | Qwen4-35B-A3B IQ4_XS | Flash-Next Q2_0 | one only (Qwen4 / FN) | p |
|---|---:|---:|---:|---:|
| **AIME 2025** avg@4 | 94.17 (113/120), pass@4 30/30 | 95.83 (115/120), pass@4 29/30 | 5 / 7 | 0.77 |
| **HumanEval+** | 89.6 (147) | 93.9 (154) | 3 / 10 | 0.09 |
| HumanEval base | 92.7 (152) | 97.0 (159) | 2 / 9 | 0.07 |
| **MBPP+** | 75.4 (285) | 77.5 (293) | 17 / 25 | 0.28 |
| **GSM8K** (500) | 96.6 (483) | 96.8 (484) | 9 / 10 | 1.0 |
| **BFCL** (536) | 69.6 (373) | 65.3 (350) | 85 / 62 | 0.07 |
| **Wikitext-2 PPL** (2 x 8K, llama.cpp) | 5.249 | 2.513 (IQ4_XS 2.039) | | |

- **No difference is significant at 5%.** Flash-Next at 2 bits leans ahead on code (HumanEval+
  +4.3 points, p 0.09), Qwen4 at 4 bits on function calling (+4.3, p 0.07). AIME and GSM8K are even.
- **BFCL by category** (`logs/q4-bfcl.out`): Qwen4 makes the parallel calls Q2_0 drops (parallel
  55.0 against 36.7) and declines when no tool fits (irrelevance 85.0 against 36.7, 29 / 0), but is
  behind on the live single and multiple-tool items (live_simple 71.7 against 85.0, live_multiple
  60.0 against 76.7). Flash-Next IQ4_XS (78.7) is ahead of both.
- **AIME:** Qwen4 finishes every sample (mean 12.3K tokens, max 127K); Flash-Next averaged 25K and
  never finished I-14. Of Qwen4's 7 misses, 5 are wrong answers spread over 5 problems and 2 have no
  integer in the box: I-13 sample 3 boxed 562/3 (gold 204), and II-14 sample 2 boxed `n=104` (the
  right number, counted wrong by the scorer's strict integer match, the same rule for every arm).

- **Perplexity: the one large gap.** The two models have the same tokenizer (sw135), so on the same
  text and chunks their PPL compares directly. Qwen4 is 5.249 (chunks 7.50 / 5.25), and Flash-Next
  is 2.513 at 2 bits and 2.039 at 4 bits (`2026-12-08-phase-sampling/logs/w2/q4-ppl.log`; llama.cpp
  with Qwen4 support, 8b8de44c, as upstream 17252c76 does not know Qwen4's tokenizer). Wikitext is
  Wikipedia: the 125B model predicts it much better, likely from knowledge and memorisation these
  task benchmarks do not test.

Speed in the same runs:

| | Qwen4-35B-A3B | Flash-Next Q2_0 |
|---|---:|---:|
| AIME tok/s over whole requests | **243.6** (1.47M tokens in 1.68 h) | 139.4 (3.0M in 6.0 h) |
| HumanEval+ / MBPP+ / BFCL seconds per item | **1.79 / 1.28 / 1.29** | 2.85 / 1.57 / 1.96 |
| Decode tok/s, median (HumanEval+ / MBPP+ / BFCL) | **264 / 257 / 204** | 152 / 162 / 124 |

## Not run

- GPQA-Diamond (needs a Hugging Face token for the gated set), LiveCodeBench v6 (`lcb_eval.py` is
  written; scoring runs a downloaded runner and model code on the box, not approved yet).
- BFCL with thinking on, which may recover the parallel calls; and a BF16 arm (not on the box).

## Files

`flashrt-suite.sh`, `ref-suite.sh`, `q2-ref.sh` (`logs/q2-ref-fail1.out`: its first start, missing
`LLAMA_CPP`), `aime-long.sh`, `q4-suite.sh`; harnesses in `bench/` (`aime_eval.py`, `evalplus_eval.py`,
`gsm8k_eval.py`, `bfcl_eval.py`, `lcb_eval.py`). `logs/`: every response (`*.jsonl`), run logs,
`evalplus-compare.out`, `ref-ppl.log`, `flashrt-kld-vs-iq4xs.log`, `q2llama-kld-vs-iq4xs.log`.
