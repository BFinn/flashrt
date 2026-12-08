# Phase-aware sampling: a different temperature for the answer after `</think>` (2026-12-08)

The claim (a post about Qwen4-35B-A3B, NVFP4 + FP8): sampling the reasoning at 0.9 and the answer
at 0.6 beats the official scores (GPQA-Diamond 87.88 against 86.90, AIME24 93.33 against 90.00)
with no loops. That is about 2 of 198 GPQA questions and 1 of 30 AIME problems. It also changes two
things at once (the reasoning's temperature and the answer's) against a baseline from another
harness.

flashrt now has the mechanism (eb6db71): chat requests take `answer_temperature`, and the engine
switches its sampling parameters on the token after `</think>` (`docs/design.md`, phase-aware
sampling). This pass checks the switch and separates the two changes on Qwen4-35B-A3B UD-IQ4_XS
(MTP spec 2), with AIME 2025 on q1's protocol: avg@4, seeds 1-4, 131,072-token budget, top_p 0.95,
top_k 20.

**Result: neither change helps on AIME 2025.**

- Reasoning at 0.9 instead of 1.0: 91.67 against 94.17 (p 0.58).
- Answer at 0.6 instead of 0.9, with identical reasoning: 92.50 against 91.67. Three of 120
  outcomes change, two for and one against.

## Results (`ps.sh`, `logs/`)

| Reasoning / answer temperature | avg@4 | pass@4 | cut at 131K | mean tokens |
|---|---:|---:|---:|---:|
| 1.0 / 1.0 (q1, `q4-aime.jsonl`, the deployed build) | **94.17** (113/120) | 30/30 | 0 | 12,273 |
| 0.9 / 0.9 (`q4-aime-t09.jsonl`) | 91.67 (110/120) | 30/30 | 2 | 11,749 |
| 0.9 / 0.6 (`q4-aime-t09a06.jsonl`) | 92.50 (111/120) | 30/30 | 2 | 11,741 |

Paired with 1.0 / 1.0 (McNemar exact):

| Arm | right only in this arm / only in 1.0 / 1.0 | p |
|---|---:|---:|
| 0.9 / 0.9 | 5 / 8 | 0.58 |
| 0.9 / 0.6 | 5 / 7 | 0.77 |

- **The answer's temperature alone.** The two 0.9 arms share seeds and the reasoning's
  parameters. The engine draws every token up to `</think>` the same way in both, so the
  reasoning is identical in all 120 pairs. Only the answers differ (118 of 120 differ in text), so
  this isolates the answer temperature exactly. Three outcomes change:
  - I-8 sample 1: right at 0.9, wrong at 0.6 (an arithmetic slip in the answer's own
    recomputation: 15/8 for 23/8).
  - II-9 sample 1: wrong at 0.9 (159), right at 0.6.
  - II-14 sample 2: `\boxed{n=104}` at 0.9 (the scorer's strict integer match counts it wrong),
    `\boxed{104}` at 0.6.

  On AIME the answer section is not a bare number: it averages ~1.7K characters and restates and
  recomputes the result, so it can go wrong. But a lower temperature there moved 3 of 120.
- **The reasoning's temperature.** 0.9 is 3 samples below 1.0 (p 0.58). Problem I-15 needed
  92-127K tokens at 1.0 (all 4 right) and ran past 131K in 2 of 4 samples at 0.9 (in both 0.9
  arms, the same two seeds). The server kept no reasoning text this time (no trace), so whether
  those are loops is not known.

So on this model, harness and budget, the post's 0.9 / 0.6 is no better than the card's 1.0 / 1.0.
Its +1 to +3 point gains are the size of the noise here: one sample is 0.83 points, and this
pass's arms differ by up to 3 samples with p > 0.5.

## Checks (`switch_check.py`, `logs/switch-check.txt`)

On the server with MTP spec 2, every check passes:

1. Greedy reasoning is deterministic.
2. answer_temperature 0 gives exactly the greedy output.
3. answer_temperature 1.5 after greedy reasoning, seeds 1-4: the reasoning matches greedy, and
   every answer differs from greedy.
4. At temperature 1.0 (sampled drafts and speculative verify), seeds 1 and 2: the reasoning is the
   same with and without answer_temperature 0, so a verify window keeps no token past `</think>`.
5. With thinking off, the field is ignored.

Without the field, the new build gives the deployed build's AIME responses token for token: I-1
and I-2 seed 1 (595 and 12,836 tokens), as in q1's `q4-aime.jsonl`.

Window 1 (`ps.out`) ran the build before the feature flag (e21a8aa): GPU ctest, engine smoke plain
and MTP, server smoke, the checks, then both AIME arms. Its perplexity step failed, because
llama.cpp upstream does not know Qwen4's tokenizer (`logs/q4-ppl.log`). Window 2 (`ps2.sh`,
`logs/w2/`) ran the build as committed (eb6db71: the engine's `phase_sampling` feature, and the
server refusing the field for an engine without it, with a unit test; `cargo test` 55 of 55):
server smoke, the checks (all pass; the ready event lists `phase_sampling`), and Qwen4's
perplexity with llama.cpp-qwen4 (5.249; compared with Flash-Next's in q1's README).

## Files

`ps.sh` (window 1), `ps2.sh` (window 2; `logs/ps2-fail1.out` is its first start, which was missing
`LLAMA_CPP` and stopped before taking the GPU), `switch_check.py`. `logs/`: AIME responses
(`q4-aime-t09*.jsonl`), run logs, server logs, smoke outputs.
