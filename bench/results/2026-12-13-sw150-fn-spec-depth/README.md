# sw150: MTP draft depth for Qwen3.8-Flash-Next on real traffic (2026-12-13)

sw149's question and method, applied to the live server's model. The live server runs
Flash-Next (GSQ-RCO Q2_0) with 2 MTP drafts per round, a depth chosen on window 9 and wikitext.
sw149 found that on Qwen4-35B deeper drafts lose on every corpus, because each verify row routes
its own experts and the misses grow. Flash-Next fits only 31-35% of its experts in VRAM, so the
same could be worse here.

**Result: 2 drafts stays the best fixed depth, but the best depth depends on the content.**

- **3 drafts:** +8.9% on code, +2.0% on tool calls, −0.7% on reasoning, −5.1% on agent turns.
- **No drafts or 1 draft:** loses everywhere, by 18-37% and 3-15%.
- **Unlike Qwen4, Flash-Next's head keeps most of its drafts on its own greedy text.** On code,
  the third draft survives in 91% of rounds; on agent turns, in 37%.
- **Choosing the depth per request** (best of 1-3, simulated from each request's measured
  histogram and the corpus's cost line) would give: code +8.9%, tools +4.2%, reasoning +0.7%,
  agent +0.3%, against fixed 2.

## Method (`w1.sh`, one window, 18:25-19:51)

Build: `qwen4-35b` at 4a72d30 (sw149's Phase 0 code: token ids in traces, teacher forcing,
drafts kept per round; plus a docs commit).

**A. Corpora:** Flash-Next's own greedy outputs, recorded through a `flashrt-server` with
`--trace-dir`. The server was configured as the live unit: MTP spec 2, the default context. The
corpora are sw149's: HumanEval+ first 40 (code), BFCL 12 per category (tools), 12 agent turns over
this repository (agent, prompts to 72K), AIME 2025 I 1-4 at 8,192 tokens (reasoning). The traces
stay on the box (`$BENCH/sw150/traces`), not committed.

| Corpus | Requests | Output tokens | Harness score; against q1's flashrt arm on the same items |
|---|---:|---:|---|
| code | 40 | 6,895 | HumanEval+ plus 37/40; q1 37/40, 0 / 0 discordant |
| tools | 132 | 10,540 | BFCL 92/132; q1 91/132 on these items (4 / 5 discordant, p = 1.0) |
| agent | 12 | 3,900 | 12 turns, all tool calls |
| reasoning | 4 | 14,778 | AIME 3/4 answered right; one cut at 8,192 |

**B. Replays:** `spec_replay.py`, forced (teacher forcing: every arm decodes the recorded tokens,
greedy argmax drafts). One engine process per run, under `MemoryMax=56G` like the live unit,
order plain, spec 1, 2, 3, 3, 2, 1, plain. Every forced token came back as sent. The two runs of
each arm agree within 0.5 tok/s. Expert cache: 8,517 slots without the head, 7,652-7,658 with it
(the head's weights take 865 slots).

## Results (`logs/w1/spec-sum.txt`, `logs/w1/spec-sum.md`)

Decode tok/s, mean of 2 runs:

| Corpus | plain | spec 1 | spec 2 (live) | spec 3 | spec 3 vs 2 |
|---|---:|---:|---:|---:|---:|
| code | 100.4 | 135.0 | 158.9 | **173.0** | **+8.9%** |
| tools | 94.6 | 119.1 | 128.8 | **131.4** | +2.0% |
| agent | 102.3 | 121.3 | **125.2** | 118.9 | −5.1% |
| reasoning | 105.8 | 134.7 | **146.5** | 145.5 | −0.7% |

Rounds and misses:

| Corpus | ms per round = a + b K | P(L≥1) / P(L≥2) / P(L≥3) | misses per token, spec 2 / 3 | hit %, spec 2 / 3 |
|---|---|---|---|---|
| code | 10.98 + 3.72 K | 0.977 / 0.954 / 0.906 | 86.2 / 87.8 | 82.5 / 82.5 |
| tools | 11.05 + 5.25 K | 0.918 / 0.841 / 0.770 | 133.6 / 149.2 | 74.3 / 72.6 |
| agent | 10.72 + 3.87 K | 0.753 / 0.533 / 0.373 | 98.7 / 114.4 | 84.1 / 84.2 |
| reasoning | 10.01 + 3.78 K | 0.842 / 0.701 / 0.569 | 83.1 / 94.7 | 85.2 / 84.7 |

- **The depth curve predicts the measured arms within 1.2%** (tokens per round at spec 1 and
  spec 2 from spec 3's histogram), as in sw149.
- **A draft costs 3.7-5.3 ms per round**, about a third of a round's base cost (10-11 ms). That
  is close to Qwen4's 2-7 ms, but Flash-Next's head is far more accurate on its own text, so the
  extra draft pays more often.
- **Why agent turns differ:** their answers are short, tool-call heavy and follow long, varied
  prompts. The head keeps the first draft in 75% of rounds against 98% on code.

### Choosing the depth per request (simulated)

From each request's own `drafts.kept` histogram at spec 3 and its corpus's cost line: the
request's decode time at K = 1, 2, 3, the best of the three per request, summed per corpus.

| Corpus | spec 1 | spec 2 | spec 3 | best per request | vs spec 2 | vs the corpus's best fixed K |
|---|---:|---:|---:|---:|---:|---:|
| code | 134.6 | 159.2 | 173.3 | 173.3 | +8.9% | 0.0% |
| tools | 118.2 | 128.6 | 131.7 | 134.0 | +4.2% | +1.8% |
| agent | 120.4 | 124.1 | 119.0 | 124.4 | +0.3% | +0.3% |
| reasoning | 133.6 | 144.7 | 145.7 | 145.7 | +0.7% | 0.0% |

This is an upper bound for a controller limited to 3 drafts that knows each request's acceptance
in advance. It says nothing about depths above 3, where code may gain more (no measurement yet).

## Next

- Spec 4 and 5 on the same corpora: whether code keeps gaining, and whether the cost line stays
  straight.
- An adaptive depth in the engine: per request, from the drafts kept so far, pick the K that
  maximizes tokens per round over round time. The decision uses only earlier rounds, so sampled
  drafting stays exact. The verify-window graphs are already captured per window size, and the
  draft chain is one graph step launched k − 1 times, so K can change per round.
- The real traffic (the live server's traces, October-November) is agent turns with tool calls
  and long prompts (median prompt 645 tokens, p90 67K), the agent corpus's shape. Any default
  change must not lose there.
