# sw149: MTP draft depth on real traffic, Qwen4-35B-A3B (plan, 2026-12-10)

**Status: plan, not run.** Rename the folder to the date of the first window when it runs. Numbers
marked *(est.)* are estimates, not measurements.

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

**Pairing.** Greedy output is identical with and without speculation (sw135). So replaying
a greedy request at every K yields the same tokens and the same routing: the arms are paired by
construction, just as `fr_bench --teacher` pairs them. The replay checks this token by token on
every request; a mismatch is a bug, so the window stops. The engine is measured rather than
fr_bench because the corpora are many short requests (BFCL answers are ~50 tokens), which
fr_bench's single-prompt `--teacher` can't take. The wikitext control still runs in fr_bench, to
connect to sw135 and sw140.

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
- whether the tokens match.

## Phase 0: tooling (code changes, gated like any other)

1. **Server traces carry token ids.** Each `--trace-dir` line gains `prompt.ids` (the rendered
   prompt's ids, which `chat.rs` already holds as `prompt`) and `output.ids` (every `token`
   event's id). Extend `trace_holds_the_request_the_output_and_the_engine_figures` in `chat.rs`.
   Gates: `cargo test`, then `server_smoke.py` against a server on the new build.
2. **The engine's done event reports drafts kept per round.** `drafts.kept` becomes an array whose
   entry a counts the rounds that kept a drafts (fr_bench's `acc_hist`, kept in `Session`). One
   spec-7 replay then gives every K's tokens per round, 1 + E[min(L, K)]. That turns W2 into a
   prediction, and W3 into a check of it. Gates: ctest, `engine_smoke.py` plain / MTP / `--reuse`.
   The change adds no work to the decode path, so it needs no KLD run; the identity check covers
   it.
3. **`bench/spec_replay.py`:** like `engine_smoke.py`, standard library only.
   - Reads trace files and starts `flashrt-engine` with the arm's flags.
   - Sends each traced request as `{"op": "generate", "prompt": <prompt.ids>, "max_new":
     len(output.ids), "sampling": greedy, "stop_ids": []}`.
   - Compares the `token` events with `output.ids`.
   - Writes one JSON line per request: corpus, generated, `decode_ms`, drafts proposed and
     accepted, `kept`, cache figures, identical.
   - `--sampled SEED` replays with the model's sampling defaults instead (W4). Identity is then
     not expected.
4. **`bench/spec_sum.py`:** arms x corpora x orders into the README tables, and the predicted
   curve from W2 against the measured one from W3.

## Windows (each one `take_gpu` from `bench/p0/lib.sh`, with sw138's watchdog)

1. **W1, corpus.** A server on the Phase 0 build at spec 2, as a test unit with `--trace-dir
   $BENCH/sw149/traces`. Run the four corpus scripts, then stop the server. Log each script's own
   scores next to q1's for the same items, as a sanity check that nothing changed.
2. **W2, depth curve.** `spec_replay.py` at spec 7 over every corpus, 2 runs. From `drafts.kept`,
   compute P(L >= j) per corpus for j = 1 ... 7 and the predicted tokens per round for each K.
   From the spec-7 rounds and plain decode, fit T(K) = T(2) + (K - 2) x dT. Output: the predicted
   best K per corpus.
3. **W3, paired arms.** Spec 2 (the default) against the predicted best K, plus K - 1 and K + 1
   for each corpus, and plain decode. One engine process per arm, arm order ABBA over 2 rounds,
   so each arm runs in both orders. Every request's tokens must be identical across all arms.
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
