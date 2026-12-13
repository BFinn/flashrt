# sw149: MTP draft depth on real traffic, Qwen4-35B-A3B (plan, 2026-12-10)

**Status: Phase 0, W1 (corpora, 2026-12-10) and W2 (depth curve, 2026-12-13) done; W3-W5 to
run. W2 answers the question no: more drafts lose on every corpus, and the curve points to 1
draft, not more (W3 tests it).** Numbers marked *(est.)* are
estimates, not measurements.

**Question.** Does Qwen4-35B-A3B on flashrt decode faster with more than 2 MTP drafts per round on
the text the server actually produces: code, tool calls, agent turns, reasoning? If yes, should
the depth be fixed, or depend on the request?

## Why now

- **Spec 2 was chosen on wikitext only** (sw135: "on this text the third draft is accepted 3% of
  the time"). The live server mostly writes code, tool calls and JSON, where the next tokens are
  far more predictable.
- **sw135's spec 3 and spec 4 arms ran with fr_bench's drafter bug.** sw140 found that fr_bench
  multiplied the full 248,320-row LM head on every draft step, since c7066f0 (2026-09-28). That
  is ~464 us of a ~671 us step, so every extra draft was charged roughly 3x its real cost. The
  engine and server were not affected, but the depth decision was made in fr_bench.
- **Other engines draft deeper.** Basalt runs MTP with up to 8 drafts on this model. On an RTX
  5090 it reports MTP over drafter-off as 1.69x on structured output, 1.25x on conversation and
  1.11x on prose (`docs/models/qwen4-35b-a3b.md` in jesdga95/basalt, read 2026-12-10).
  Different engine, card and fixtures, so this is motivation only.
- **Qwen4's experts are 98-99.9% resident** (sw134, sw136). On Flash-Next an extra draft row
  pulled new experts over PCIe, which is why adaptive draft length lost there (sw114). That
  reason does not carry over.

## Prediction, written before running *(est.)*

From sw140 at 2K, MTP spec 2 took 8.04 ms per round (draft 0.66, verify 7.15, commit 0.23) for
2.056 tokens. sw135's verify times (spec 2 / 3 / 4: 8.05 / 8.86 / 10.01 ms; verify was not
affected by the bug) put one more draft at about **+1.0-1.4 ms per round**: a verify row plus a
draft step.

Going from K to K+1 drafts pays only if the extra draft is reached and kept often enough. With
E(K) tokens per round and T(K) ms per round, the rule is

```latex
P(L \ge K+1) > E(K) \cdot \frac{\Delta T}{T(K)}
```

Here L is the number of drafts that would be kept. At K = 2 that means P(L >= 3) > ~0.31: the
third draft must survive in about a third of rounds. Wikitext is far below that. If per-draft
acceptance on structured output is near the ~94% that Basalt's fixtures show, code and tool calls
clear it easily. Conversation and prose probably do not. **Expected result:** a gain of tens of
percent on tool calls and code, nothing or a small loss on prose and reasoning, so depth should
probably depend on the content.

## Design

**Arms.** `flashrt-engine` with `--mtp $D --spec K --draft-vocab $R`, for K = 1 ... 7. K = 7 is
the largest verify window (8 rows) that the fast host already allocates
(`alloc_moe_fast_host(..., max(W, 8))`, `engine/session.cpp`). Plain decode (no `--mtp`) is
included for reference.

**Pairing: teacher forcing in the engine.** Greedy decoding gave the same tokens with and
without speculation in sw135, but that is not guaranteed across arms. Greedy tokens can depend on
the expert cache's content (`engine_smoke.py`'s notes, sw92). The prefill's chunk length comes
from free VRAM, which the window graphs of each K change, and chunk boundaries move Qwen4's
logits (sw136). So the replay sends each recorded output as `force`. The engine emits the forced
token at every position and keeps the head's argmax drafts while they equal it, which is
fr_bench's `--teacher` rule. Every arm then decodes the same tokens and routes alike, whatever
the numerics. The replay checks that the engine emitted exactly the forced ids.

The engine is measured rather than fr_bench because the corpora are many short requests (BFCL
answers are ~50 tokens), which fr_bench's single-prompt `--teacher` can't take. The wikitext
control still runs in fr_bench, to connect to sw135 and sw140. One `--no-force` run per corpus
records how often unforced greedy replays match the recording, for information only.

**Corpora:** greedy outputs of the current build, through the server, recorded with
`--trace-dir`. Sizes below are *(est.)*.

| Corpus | Source | Requests | Output tokens |
|---|---|---:|---:|
| code | `evalplus_eval.py --dataset humaneval --n 40` (greedy, thinking off) | 40 | ~12K |
| tools | `bfcl_eval.py --max-per-cat 12` (greedy, 11 categories) | ~130 | ~7K |
| agent | `agent_trace.py --repo $FLASHRT --turns 12 --temperature 0` | 12 | ~6K, context up to ~40K |
| reasoning | `aime_eval.py --samples 1 --temperature 0 --max-tokens 8192`, 4 problems | 4 | ~25K |
| control | `$BENCH/sw134/wiki.ids.txt` in fr_bench, as in sw135 and sw140 | | 6 x 128 |

The traces hold whole conversations. They stay in `$BENCH/sw149/traces` and are not committed
(engine.md: request traces).

**Measures, per request and summed per corpus:**
- decode tok/s (generated / `decode_ms`);
- tokens per round;
- the histogram of drafts kept per round;
- expert-cache hits, misses and slots, since deeper windows route more distinct experts;
- that the forced tokens came back as sent.

## Phase 0: tooling (code changes, gated like any other)

1. **Server traces carry token ids.** Each `--trace-dir` line gains `prompt.ids` (the rendered
   prompt's ids, which `chat.rs` already holds as `prompt`) and `output.ids` (every `token`
   event's id). Extend `trace_holds_the_request_the_output_and_the_engine_figures` in `chat.rs`.
   Gates: `cargo test`, then `server_smoke.py` against a server on the new build.
2. **The engine's done event reports drafts kept per round.** `drafts.kept` is an array whose
   entry a counts the rounds that kept a drafts (fr_bench's `acc_hist`, kept in `Session`). One
   spec-7 replay then gives every K's tokens per round, 1 + E[min(L, K)]. That turns W2 into a
   prediction, and W3 into a check of it.
3. **Teacher forcing in the engine.** A `generate` op may carry `force` (docs/design.md, Engine
   protocol): the i-th generated token is `force[i]`, and drafts are the head's argmax. Requests
   without `force` take the same path as before. Gates for 2 and 3: ctest, then `engine_smoke.py`
   plain / MTP (spec 2) / `--reuse` on the build before and on this one. Runs are deterministic,
   so each request's printed tokens must be the same on both builds. The output fingerprint
   (sw112) does not cover this: fr_bench and fr_kld don't use `Session`. Then one forced replay
   must emit exactly the forced ids. The default path does no new work, so no KLD run is needed.
4. **`bench/spec_replay.py`:** like `engine_smoke.py`, standard library only.
   - Reads trace files per corpus and starts `flashrt-engine` with the arm's flags.
   - Sends each traced request as `{"op": "generate", "prompt": <prompt.ids>, "max_new":
     len(output.ids), "sampling": greedy, "stop_ids": [], "force": <output.ids>}`, in the
     recorded order, so prefix reuse works as it did in the recording.
   - Stops on a request whose emitted tokens are not the forced ones.
   - Writes one JSON line per request: corpus, generated, `decode_ms`, drafts (proposed, accepted,
     `kept`), cache figures, match.
   - `--no-force`: greedy without forcing, reporting each request's common prefix with the
     recording. `--sampled SEED`: the given sampling, no forcing (W4).
5. **`bench/spec_sum.py`:** arms x corpora into tables:
   - tok/s per run, its mean, tokens and ms per round, and the difference from spec 2;
   - from the deepest arm's histogram, P(L >= K) and the predicted tokens per round;
   - predicted tok/s from a straight line of ms per round against K, next to the measured
     values.

**Phase 0 status (2026-12-10): done, gates passed.** `spec_replay.py` and `spec_sum.py` were
first tested against a fake engine (forced, `--no-force` and `--sampled` modes; a forced
mismatch exits 1; traces without ids are skipped and counted). Then window 0 (`w0.sh`,
`logs/w0.out`, `logs/w0/`, 11:48-11:52, the live server stopped and restarted) ran on the box:

- `cargo test`: 55 of 55, including the extended trace test (before the window: no GPU needed).
- ctest with the GPU tests: 22 of 22 (`Testing/Temporary/LastTest.log`; `w0.out`'s tail shows
  only the label line).
- `engine_smoke.py` plain, MTP spec 2 and `--reuse`, on the base build (the same commit without
  Phase 0) and on Phase 0's: all pass, and every request's tokens and counts are the same
  (`smoke-*-{base,new}.txt`, compared without timings and the new `kept`). The new done event
  reads e.g. `'kept': [9, 15, 8]` (64 drafts: 32 rounds, 31 kept).
- `server_smoke.py` on the new server with `--trace-dir`: all checks pass; 14 trace lines, all
  with `prompt.ids` of the right length and `output.ids`.
- `spec_replay.py` forced over those 12 replayable requests at spec 2 and spec 4: every token
  came back as forced. The requests average 32 tokens, so their tok/s (154 and 102) says nothing
  about depth: they are mostly per-request overhead.
- **Why forcing is needed:** `--no-force` greedy replay matched 8 of the 12 recordings. Three of
  the four that differ were sampled requests (expected), but one was greedy (temperature 0): it
  left the recording after 4 of 52 tokens. Greedy identity does not hold across processes.

## Windows (each one `take_gpu` from `bench/p0/lib.sh`, with sw138's watchdog)

1. **W1, corpus.** A server on the Phase 0 build at spec 2, as a test unit with `--trace-dir
   $BENCH/sw149/traces`. Run the four corpus scripts, then stop the server. Log each script's own
   scores next to q1's for the same items, as a sanity check that nothing changed.
2. **W2, depth curve.** `spec_replay.py` at spec 7 and spec 2 over every corpus, 2 runs each,
   in alternating order. `spec_sum.py` turns spec 7's `drafts.kept` into P(L >= j) per corpus
   and the predicted tokens per round for each K. It fits ms per round through spec 2 and
   spec 7. Output: the predicted best K per corpus.
3. **W3, paired arms.** Spec 2 (the default) against the predicted best K, plus K - 1 and K + 1
   for each corpus, and plain decode. One engine process per arm, arm order ABBA over 2 rounds,
   so each arm runs in both orders. Every arm is forced to the same tokens.
   Also, in fr_bench on the wikitext control: spec 2 / 3 / 4, `--teacher`, 6 windows, both
   orders, which redoes sw135 without the drafter bug.
4. **W4, sampled.** The live server samples (model defaults; AIME at temperature 1.0). Since
   teacher forcing keeps argmax drafts, sampled drafts are measured on sampled runs (CLAUDE.md):
   - spec 2 against the W3 winner, agent and code corpora, the server's default sampling;
   - seeds 1-3 in both orders, so 6 windows per arm;
   - report the mean and spread of decode tok/s and drafts kept per round;
   - `fr_bench --dist-test 200 --spec K` at the winning K checks that sampled drafting stays
     exact at that depth.
5. **W5, checks on the build that would ship:**
   - `fr_kld ... --window K+1` (verify windows with random rejected tails at the new width; only
     window 3 was KL-checked on Qwen4, in sw135);
   - ctest with the GPU tests;
   - `engine_smoke.py` plain, MTP at K and `--reuse`;
   - if the default changes, `server_smoke.py` against a server started with it;
   - VRAM after load at K (the window graphs and scratch take some of the expert cache), with the
     slot count reported.

## W1, corpora: done (2026-12-10, 18:16-18:22)

`w1.sh`, `logs/w1.out`, `logs/w1/`. One flashrt-server on Phase 0's build (`1d69717`),
Qwen4-35B-A3B UD-IQ4_XS, MTP spec 2, `--ctx 131072`, started fresh for each corpus with its own
`--trace-dir`. Every trace line carries prompt and output ids. The traces are in
`$BENCH/sw149/traces/<corpus>` (6.6 MB) and are not committed.

| Corpus | Requests | Output tokens | Prompt tokens | Harness score |
|---|---:|---:|---|---|
| code | 40 | 9,631 | short | HumanEval+ first 40: base 39/40, plus 38/40 |
| tools | 132 | 13,743 | short | BFCL, 12 per category: 84/132 (63.6%) |
| agent | 12 | 520 | 352 to 71,571 | 12 turns, all tool calls |
| reasoning | 4 | 10,718 | short | AIME 2025 I 1-4, temperature 0: 3/4 (one cut at 8,192) |

The control (wikitext) is in fr_bench, not recorded here.

**Sanity check against q1** (the same items, the same settings, on the deployed build `16b40df`):
- HumanEval+: identical to q1, item by item (38 both, 0 / 0 discordant, the same mean of 241 tokens).
- BFCL: 84/132 (63.6%) against q1's 90/132 (68.2%) on the same items. 88 of 132 responses
  (66.7%) are identical. Of the items right in one run only, 8 were right in q1 and 2 here:
  McNemar p = 0.109, not significant. The engine code between `16b40df` and this build changed
  only phase-aware sampling, which these requests don't use, and W0 showed Phase 0 decodes the
  same tokens as its base. The servers differed in `--ctx` (139,264 in q1, 131,072 here), which
  changes the expert cache's size, and greedy decoding is not reproducible across processes (in
  W0 one greedy replay left its recording after 4 tokens). The cause isn't established. For the
  depth study it doesn't matter: the replays force the recorded tokens.

**What the corpora change in the plan:**
- **The agent corpus is small in tokens:** every turn is a tool call of 32-65 tokens, 520 in all
  (est. was ~6K). At spec 2 that is about 250 verify rounds, enough for a kept histogram but
  thin for a tok/s difference between arms. Its context did grow past the estimate, to 71.6K
  (est. ~40K), so the replays use `--ctx 131072`.
- **The agent turns decode at 89-178 tok/s, with 22-64 expert misses per token,** rising with
  context (cache hits 95% at 352 tokens, 85-87% past 40K). Deeper windows route more distinct
  experts per round, so at long context a deeper K may pay in misses what it wins in rounds:
  W2 reports misses per token per arm, as the Measures list says.
- **Code and tools have the most tokens,** and they are the corpora where the plan expects deeper
  drafts to pay.

## W2, depth curve: done (2026-12-13, 17:45-18:12)

`w2.sh`, `logs/w2.out`, `logs/w2/` (`spec-sum.txt`, `spec-sum.md`). `spec_replay.py`, forced,
over W1's four corpora, one engine process per run (Phase 0's build `1d69717`, `--ctx 131072`),
order spec 7, 2, 2, 7. Every forced token came back as sent. Expert cache 7,014 slots at spec 2
and 7,006 at spec 7. The two runs of each arm agree to 0.3 tok/s or better, so run-to-run spread
is far below every difference below.

**Measured** (decode tok/s, mean of 2 runs; misses = routed experts not in the VRAM cache, per
generated token):

| Corpus | spec 2 tok/s | spec 7 tok/s | spec 7 vs 2 | tokens/round 2 / 7 | ms/round 2 / 7 | misses/token 2 / 7 |
|---|---:|---:|---:|---|---|---|
| code | 260.7 | 123.2 | -52.7% | 2.566 / 2.912 | 9.85 / 23.64 | 8.1 / 31.9 |
| tools | 205.7 | 82.2 | -60.0% | 2.395 / 2.601 | 11.73 / 31.89 | 16.3 / 69.8 |
| agent | 133.2 | 52.4 | -60.7% | 2.435 / 2.660 | 18.68 / 51.97 | 40.2 / 134.1 |
| reasoning | 269.4 | 132.1 | -50.9% | 2.370 / 2.573 | 8.80 / 19.47 | 3.4 / 16.6 |

**Depth curve** from spec 7's drafts kept per round: P(L >= j), the share of rounds whose first j
drafts all match.

| Corpus | rounds | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | P(L>=5) |
|---|---:|---:|---:|---:|---:|---:|
| code | 6,610 | 0.921 | 0.624 | 0.249 | 0.082 | 0.026 |
| tools | 10,488 | 0.896 | 0.504 | 0.154 | 0.037 | 0.008 |
| agent | 382 | 0.969 | 0.497 | 0.178 | 0.016 | 0.000 |
| reasoning | 8,330 | 0.864 | 0.489 | 0.166 | 0.042 | 0.009 |

The curve predicts spec 2's tokens per round within 0.8% on every corpus (code 2.546 predicted,
2.566 measured; tools 2.400 / 2.395; agent 2.466 / 2.435; reasoning 2.353 / 2.370), so the
prediction from one deep run holds.

**Why the prediction was wrong.** Both of its inputs were off:
- **A draft costs 2-7 ms per round, not 1.0-1.4.** The straight lines through spec 2 and 7
  give 2.76 (code), 4.03 (tools), 6.66 (agent) and 2.13 (reasoning) ms per extra draft. The cost
  is expert-cache misses: each verify row routes its own experts, and misses per token grow
  about 4x from spec 2 to spec 7. The longer the context and the more varied the text, the
  worse: the agent corpus misses most. sw135's verify times came from fr_bench on wikitext at
  2K, with a warm cache.
- **The third draft survives in 15-25% of rounds,** against the ~31% needed even at the old
  cost (code 0.249, the best). Structured output is not near Basalt's 94% per draft here: the
  first draft is kept in 86-97% of rounds, the second in about 50-62%.

**Prediction for W3** *(est.)*, from the curve and the straight line extrapolated to K = 1,
outside the two measured depths:

| Corpus | spec 1 (pred.) | spec 2 (meas.) | spec 1 vs 2 (pred.) |
|---|---:|---:|---:|
| code | 271.1 | 260.7 | +4% |
| tools | 246.5 | 205.7 | +20% |
| agent | 163.8 | 133.2 | +23% |
| reasoning | 279.5 | 269.4 | +4% |

Treat these with care: the line's intercept implies plain decode at 4.33 ms per token on code
(231 tok/s), faster than any plain decode measured on this box (sw140: 203.7 tok/s on wikitext
at 2K). If the true cost per draft is smaller at low K than the line says, spec 1's gain shrinks
or disappears. W3 measures it.

**W3 changes accordingly.** The plan's arms were spec 2, the best K, K - 1 and K + 1, and plain.
With K = 1 they reduce to **plain, spec 1 and spec 2**, forced on all four corpora, ABBA (plain,
spec 1, spec 2, spec 2, spec 1, plain). The fr_bench wikitext control runs spec 1 / 2 and plain
with `--teacher`, 6 windows, both orders, instead of spec 2 / 3 / 4.

## Decisions, fixed in advance

- **Make spec K the default** if, on code, tools and agent, K beats spec 2 by more than the
  spread between orders in W3, and the sampled W4 run agrees (the mean beats spec 2's range, with
  6 windows each); reasoning and wikitext must lose no more than 1%. Then update
  `docs/sweet-spots.md` and the server's start line in the Runbook.
- **If the gain depends on the content** (structured output wins and prose loses), keep spec 2
  as the default and open a follow-up for request-dependent depth. Options, cheapest first:
  - the server picks K when the request has tools or a `response_format`. This needs a per-request
    `spec` in the protocol; the window graphs for every K up to 7 can be captured at start;
  - confidence-gated drafting in the engine (fr_bench's `--draft-pmin`, which today drafts step
    by step, would need the chained draft with an early stop on the GPU).
- **If no K beats spec 2 by more than the spread,** record that and close the question. The next
  step is then a better drafter (DFlash2), not a deeper one.

## Committed afterwards

The scripts (`w1.sh` ... `w5.sh`, `checks.sh`), the replay and fr_bench logs, `spec_sum.py`'s
tables and this README, all through `bench/scrub.py`. Traces and the corpora's prompt and output
ids are not committed. The per-request replay lines record counts and timings, not text.

## Out of scope

Depth at long context (sw136 measured acceptance falling from 88% at 1K to 44% at 250K;
revisit at the chosen K only if the agent corpus shows a depth trend). Forced-token drafts for
tool-call syntax. DFlash2. Flash-Next (its drafts cost PCIe misses: sw114).
