# sw151: adaptive MTP draft depth for Qwen3.8-Flash-Next, and spec 4 / 5 (2026-12-13)

sw150's next step. The engine now picks each round's draft count from the acceptance it has seen
so far (`--spec-adapt`, at most `--spec K` drafts). This window runs it at up to 5 drafts against
fixed 2 (the live server's setting), 4 and 5, on sw150's corpora and traces.

**Result: adaptive depth up to 5 loses to fixed 2 on three corpora out of four. Code +2.0%,
reasoning −1.0%, agent −2.3%, tools −4.3%. Fixed 4 and 5 lose everywhere except code (−0.4%,
+1.2%). Spec 3 stays the best fixed depth for code (+8.3%) and tools (+1.4%).**

The cause: going from 3 to 4 drafts costs about 7 ms more per round. Every other extra draft
costs about 4 ms. Every corpus shows this step:

| ms per round | spec 2 | spec 3 (sw150) | spec 4 | spec 5 |
|---|---:|---:|---:|---:|
| code | 18.32 | 22.14 (+3.8) | 29.26 (**+7.1**) | 33.54 (+4.3) |
| tools | 21.41 | 26.80 (+5.4) | 35.36 (**+8.6**) | 40.99 (+5.6) |
| agent | 18.40 | 22.32 (+3.9) | 29.47 (**+7.2**) | 33.76 (+4.3) |
| reasoning | 17.41 | 21.38 (+4.0) | 28.42 (**+7.0**) | 32.61 (+4.2) |

The controller's cost model is linear (each draft costs `--spec-cost` 0.38 of a round's base
cost), so it went too deep. Code ran mostly 5 drafts (1,100 of 1,314 rounds). Tools ran 3 or more
in 78% of rounds. The per-round depth chosen is in each replay line's `drafts.depth`.

The 4→5 token verify window crosses a kernel limit. The fused hc mix and the fused GDN kernel
take windows of at most 4 tokens. Above that, the hc mix dequantizes its Q8P down weight to BF16
on every call, twice per layer, and the GDN layers take the two-launch path. sw152 lifts that
limit.

## Method (`w1.sh`, one window, 19:58-21:17)

Build: `qwen4-35b` at 4a72d30 plus the adaptive depth (this commit). Flash-Next GSQ-RCO Q2_0 with
the Q8_0 MTP head and the draft vocab, as the live server.

- **A. Gates:** ctest with the GPU tests 22 of 22. Engine smoke plain, MTP spec 2 and `--reuse`
  pass. Adaptive (spec 5) passed every check except one expectation in the test: after a request
  ending on a kept draft, the next request reuses one more token than the test allowed (2,112, not
  2,111). The engine was right: the target had already run that draft. The test now accepts
  either count when drafts were proposed (`bench/engine_smoke.py`).
- **B. Replays:** `spec_replay.py`, forced (teacher forcing on sw150's recorded Flash-Next outputs,
  greedy argmax drafts), one engine process per run under `MemoryMax=56G`. Order: spec 2,
  adapt 5, spec 4, spec 5, spec 5, spec 4, adapt 5, spec 2. Every forced token came back as sent.
  The two runs of each arm agree within 0.3 tok/s. Spec 2 matches sw150's spec 2 within 0.6%.

## Results (`logs/spec-sum.txt`; with sw150's plain, spec 1 and spec 3: `logs/spec-sum-with-sw150.txt`)

Decode tok/s, mean of 2 runs (plain, spec 1 and spec 3 from sw150, same corpora and build except
the adaptive code):

| Corpus | plain | spec 1 | spec 2 (live) | spec 3 | spec 4 | spec 5 | adapt ≤5 | adapt vs spec 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 100.4 | 135.0 | 159.8 | **173.0** | 159.1 | 161.6 | 162.9 | +2.0% |
| tools | 94.6 | 119.1 | 129.6 | **131.4** | 117.6 | 114.8 | 124.1 | −4.3% |
| agent | 102.3 | 121.3 | **125.8** | 118.9 | 97.8 | 90.0 | 123.0 | −2.3% |
| reasoning | 105.8 | 134.7 | **147.2** | 145.5 | 123.9 | 118.0 | 145.8 | −1.0% |

Draft acceptance from the spec 5 arm, P(L ≥ j) for j = 1..5:

| Corpus | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| code | 0.972 | 0.946 | 0.895 | 0.846 | 0.797 |
| tools | 0.902 | 0.826 | 0.754 | 0.666 | 0.601 |
| agent | 0.738 | 0.505 | 0.349 | 0.263 | 0.197 |
| reasoning | 0.823 | 0.673 | 0.548 | 0.444 | 0.360 |

- **The head stays accurate deep on code:** the fifth draft survives in 80% of rounds. With the
  extra 3 ms gone (each draft above 3 at ~4 ms, as below 3), spec 4 and 5 on code would come to
  about 179 tok/s, +3.5% over spec 3 and +12% over spec 2. That is the case for sw152.
- **Misses per token grow with depth** (code 86 / 88 / 91 / 95 at spec 2-5; tools 134 / 149 /
  165 / 181). Each verify row routes its own experts; that cost is real and stays.
- **Depth-curve note:** `bench/spec_sum.py` built its depth curve and cost line from the deepest
  arm, which was the adaptive one. Its histogram mixes rounds of different depths, so the curve
  was wrong. The script now uses fixed-depth arms only; the summaries here were regenerated with
  it. The window's own `logs/w1/spec-sum.txt` is the old output.

## Engine change (kept, off by default)

`--spec-adapt [--spec-cost C]` (`engine/session.cpp`): per conditional depth j, an exponential
average (1/32) of whether draft j was accepted given drafts 1..j−1 were. Depths not tried in a
round decay toward the deepest tried. Each round takes the K ≤ `--spec` that maximizes
(1 + Σ_{j≤K} Π_{i≤j} a_i) / (1 + C K). Only earlier rounds inform a round's choice, so sampled
drafting stays exact. A round cut at the phase-switch token does not update the estimates. The
done event reports rounds by depth (`drafts.depth`).

## Next

- sw152: the fused hc mix and GDN kernels for windows of 5-8 tokens, then spec 4 / 5 and
  adaptive again.
- The controller needs the real cost per depth, not a straight line. Either a measured table or
  round times taken online (the engine already syncs once per round).
