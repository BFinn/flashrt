# sw153: confident-prefix verification and the learned draft cost, Qwen3.8-Flash-Next (2026-12-14)

sw152 made the round cost linear in depth (about 11 ms + 4 ms per draft). This window tries two
ways to choose each round's depth:

- **Confident prefix** (`--spec-stop P`, new): draft 7, then verify the leading drafts while the
  product of their top probabilities under the head stays ≥ P (at least one). Argmax drafts use the
  draft's own probability. Sampled drafts use the largest probability in q, which is fixed before
  the draw, so speculative sampling stays exact.
- **Adaptive depth with a learned cost** (`--spec-adapt --spec-cost auto`, new). The per-draft cost
  comes from a line fitted to the measured round times, not from the fixed 0.38.

Arms: fixed spec 2 (the live server), spec 3 and spec 7. Every run logs its rounds
(`FLASHRT_ROUND_LOG=1`), so other rules can be simulated from spec 7's rounds
(`bench/round_sim.py`, new).

**Result: neither is adopted as built.**
- **Confident prefix at P = 0.5** against spec 2: +17.5% on code, +1.3% on tools, +1.3% on
  reasoning, −5.9% on agent. P = 0.3 is worse on every corpus.
- **Why it loses:** the build always drafts all 7, which costs ~2.4 ms per round more than drafting
  2. On agent, 2.1 drafts are verified on average.
- **Learned cost:** 0.5-1.8% below sw152's fixed 0.38 on every corpus.
- **Simulator:** about 4% optimistic for the confident prefix and 4% pessimistic for fixed depths.
  It ranks rules reliably only within one family.
- **What it supports:** stopping the draft chain at the first unconfident step. That saving is pure
  draft time, which the logs measure directly. That is sw154.

## Results (`logs/w1/spec-sum.txt`; the replay files are gzipped, and both scripts read them as they are)

Decode tok/s, mean of 2 runs per arm (the two runs agree within 0.6 tok/s). Forced replays of
sw150's traces.

| Corpus | spec 2 (live) | spec 3 | spec 7 | prefix P = 0.3 | prefix P = 0.5 | adapt ≤ 5, learned cost | P = 0.5 vs spec 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 156.5 | 173.4 | 178.2 | 182.0 | **183.9** | 180.8 | **+17.5%** |
| tools | 126.9 | **132.1** | 114.9 | 122.7 | 128.5 | 131.0 | +1.3% |
| agent | **123.9** | 119.8 | 83.2 | 112.8 | 116.6 | 121.8 | −5.9% |
| reasoning | 144.6 | 146.2 | 115.7 | 141.7 | **146.4** | 143.6 | +1.3% |

Spec 2 and spec 3 reproduce sw151/sw152 within 2% (spec 3: 173.4 / 132.1 / 119.8 / 146.2 against
sw152's 173.7 / 132.3 / 119.7 / 146.0).

**Learned cost** against sw152's adaptive at the fixed cost 0.38 (same traces; spec 3 matches
across the two windows): code 180.8 vs 181.7, tools 131.0 vs 131.9, agent 121.8 vs 122.4, reasoning
143.6 vs 146.3. Not adopted. The option stays, off by default.

**Confident prefix, rounds:**
- **Drafts verified on average** at P = 0.5: code 6.24, tools 5.31, agent 2.11, reasoning 3.43. At
  P = 0.3: 6.59, 6.02, 2.98, 4.39.
- **Draft phase:** 2.8-2.9 ms per round in every arm that drafts 7. The fit over all arms is
  0.13-0.19 + 0.38-0.39 ms per draft.
- **What that costs on agent:** spec 2 drafts in about 1.0 ms, so the confident prefix spends ~2 ms
  more per round on drafts it does not verify. That is 9% of agent's 21.5 ms round.

## Calibration of the head (spec 7 rounds, every draft step)

The product of the top probabilities up to draft j, against how often the target kept drafts 1..j:

| product | 0-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kept | 0.03 | 0.12 | 0.19 | 0.27 | 0.33 | 0.46 | 0.52 | 0.61 | 0.69 | 0.95 |

The ranking is good but the head is overconfident in the middle. A draft is worth verifying when
its chance of being reached exceeds its cost in tokens:
- agent: ~4 ms × 0.12 tok/ms ≈ 0.45
- code: ~4 ms × 0.19 tok/ms ≈ 0.7

Corrected for the overconfidence, those correspond to products of about 0.6-0.8. This window's
0.3 and 0.5 were too low, and the simulation agrees: its best thresholds are 0.7-0.8.

## The simulator (`bench/round_sim.py`, `logs/round-sim.txt`)

Spec 7's rounds hold each draft's probability and how many drafts the target kept, so a rule that
verifies j drafts keeps min(kept, j). Time per round is fitted from all arms. Against the measured
arms, its predictions:

| | code | tools | agent | reasoning |
|---|---:|---:|---:|---:|
| spec 2 | −0.4% | −3.0% | −3.4% | −3.9% |
| spec 3 | −1.2% | −3.6% | −4.2% | −4.5% |
| spec 7 | +0.4% | −0.3% | −4.4% | −0.2% |
| prefix P = 0.3 | +1.4% | +2.8% | +2.4% | +1.3% |
| prefix P = 0.5 | +2.8% | +3.4% | +5.2% | +2.2% |

The error has a cause. The source rounds start where spec 7's rounds started, so each stretch of
text is weighted by how many spec 7 rounds it took:
- Fixed shallow depths spend more rounds in easy stretches, where acceptance is high. The model
  underweights those stretches, so it underpredicts fixed depths.
- The confident prefix shortens rounds in hard stretches, which the model underweights, so it
  overpredicts.

Tokens per round carry the error. Round times are predicted within ~1%.

What the model does give reliably is the draft time an early stop saves. That is the draft fit
times the drafts not made, about 1.7 ms per round on agent at P = 0.5. Adding it to the measured
P = 0.5 arm estimates an early-stopping chain:

| Corpus | estimate | vs spec 2 |
|---|---:|---:|
| agent | ~126 tok/s | +2% |
| reasoning | ~156 tok/s | +8% |
| code | ~185 tok/s | +18% |
| tools | ~130 tok/s | +2.5% |

Higher thresholds should add more. sw154 measures it.

## Gates (`logs/w1/`)

- `test_hc_decode` passes at T = 1..8 for both shapes. That verifies sw152's shared-memory fix;
  sw152 was pushed after this.
- ctest with the GPU tests: 22 of 22.
- Engine smoke: plain, MTP spec 2, the confident prefix at spec 7 (sampled requests included),
  adaptive with the learned cost, and `--reuse`: all pass.
- No KLD run: nothing here changes the target's logits.
- Every forced token came back as sent.

## Method (`w1.sh`, one window, 23:19-01:13)

Build: `qwen4-35b` at bc36c7e (sw152) plus this commit's engine change. Flash-Next GSQ-RCO Q2_0
with the Q8_0 MTP head and the draft vocab, as the live server. `spec_replay.py`, forced on sw150's
traces, which are not committed. One engine process per run under `MemoryMax=56G` with the sw138
watchdog. Order: spec2 spec7 cum50 cum30 adapt5a spec3 spec3 adapt5a cum30 cum50 spec7 spec2.

## Engine change

- `--spec-stop P` (`engine/session.cpp`): see above. It does not combine with `--spec-adapt`.
  `--spec` is now checked to be 0..7.
- `--spec-cost auto`: a decayed least-squares line (1/64) of round ms against depth, with a weak
  prior at the fixed cost. The cost is the slope over the intercept.
- `MtpHead::draft_chain(.., tops)`: each step's top probability comes back in the same sync.
  `k_draft_row` now records q's largest probability for sampled drafts, as argmax drafts already
  did.
- `FLASHRT_ROUND_LOG=1`: the done event's `drafts.rounds` holds one entry per round: drafted,
  verified, kept, start ms, draft ms, verify ms, then the top probabilities.

## Next (sw154)

- Stop the draft chain at the first unconfident step, with one host sync per step.
- Measure P = 0.6 and 0.8, plus an early-stop on/off A/B at 0.8.
- Add sampled arms: about 46% of the live server's requests sample (temperature 1.0 or 0.6,
  top-p 0.95).
