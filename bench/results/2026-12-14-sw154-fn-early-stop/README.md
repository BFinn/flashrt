# sw154: the confident prefix with an early-stopping draft chain, Qwen3.8-Flash-Next (2026-12-14)

sw153's confident prefix (`--spec 7 --spec-stop P`) verified only the leading drafts whose
cumulative top probability under the MTP head stayed ≥ P. It always drafted all 7, though, and the
unverified drafts cost ~2 ms per round on agent turns. That made it lose to spec 2 there. This
change stops the draft chain at the first step the rule would not verify. The chain runs one graph
launch per step and reads that step's top probability back (one 4-byte copy and sync per step). The
rule itself is unchanged, so the verified prefix is identical with and without the early stop.
`FLASHRT_STOP_DRAFT_ALL=1` restores drafting all 7 in the same build, which gives an A/B.

**Result: adopted. `--spec 7 --spec-stop 0.8` beats spec 2 (the live server) on every corpus, forced
and sampled. Forced: code +19.3%, tools +7.1%, agent +1.8%, reasoning +6.6%. It also beats spec 3,
the best fixed depth on tools. Sampled at temperature 1.0: +16.0% / +4.0% / +2.2% / +4.0%. The
early stop alone is worth +9.1% on agent and +5.8% on reasoning at the same verified prefix.**

## Forced replays (`logs/w1/spec-sum.txt`)

Decode tok/s, mean of 2 runs per arm. Forced replays of sw150's traces. The two runs of each arm
agree within 0.3 tok/s.

| Corpus | spec 2 (live) | spec 3 | P = 0.6, early stop | P = 0.8, draft all 7 | **P = 0.8, early stop** | vs spec 2 | early stop vs draft all |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 156.9 | 173.1 | 184.9 | 185.6 | **187.2** | **+19.3%** | +0.9% |
| tools | 127.2 | 131.8 | 132.6 | 134.0 | **136.2** | **+7.1%** | +1.6% |
| agent | 123.9 | 119.6 | 125.6 | 115.6 | **126.1** | **+1.8%** | +9.1% |
| reasoning | 144.7 | 145.8 | 153.4 | 145.8 | **154.3** | **+6.6%** | +5.8% |

Spec 2 and spec 3 reproduce sw153 within 0.5 tok/s. P = 0.8 with all 7 drafted reaches the same
tokens per round as with the early stop (6.116 / 4.831 / 2.225 / 3.082): the verified prefixes are
the same, and only the draft time differs.

**Where the early stop saves** (per round, from the round logs):

| Corpus | drafted, all 7 → early stop | draft ms | verified | ms/round |
|---|---|---|---:|---|
| code | 7 → 5.77 | 2.85 → 2.48 | 5.38 | 32.71 → 32.42 |
| tools | 7 → 4.89 | 2.82 → 2.11 | 4.29 | 35.94 → 35.35 |
| agent | 7 → 2.52 | 2.91 → 1.20 | 1.56 | 19.17 → 17.57 |
| reasoning | 7 → 3.35 | 2.79 → 1.49 | 2.46 | 21.07 → 19.97 |

The round time falls by about the draft time saved (agent: 1.71 ms less drafting, 1.60 ms shorter
rounds). The per-step sync costs little. The early-stop chain spends 0.43-0.48 ms per draft made,
against 0.40-0.42 ms when all 7 run back to back. Both figures include the per-round setup.

**P = 0.6 against 0.8:** 0.8 is ahead on every corpus (code +1.2%, tools +2.7%, agent +0.4%,
reasoning +0.6%). At 0.6, more drafts are verified (agent 1.88 vs 1.56) and kept less often.

## Sampled replays (`logs/w1/spec-sum-sampled.txt`)

Temperature 1.0, top-p 0.95, top-k 20, seeds 1 and 2. That is the live server's most common
sampled setting. Sampled runs are not teacher-forced: every run writes its own text. So the two
runs of an arm differ more (code 180.3 / 175.8, reasoning 150.2 / 144.1).

| Corpus | spec 2 | P = 0.8, early stop | change |
|---|---:|---:|---:|
| code | 153.5 | 178.0 | **+16.0%** |
| tools | 124.2 | 129.2 | **+4.0%** |
| agent | 124.1 | 126.8 | **+2.2%** |
| reasoning | 141.4 | 147.2 | **+4.0%** |

Each seed alone is also a win on every corpus.

## Calibration (`logs/calibration.txt`, `bench/calib_sum.py`, new)

Below are kept rates for verified drafts, binned by the product of top probabilities, for drafts
past the first. The forced run is r2 and the sampled runs are r7 and r8.

| product | 0.80-0.85 | 0.85-0.90 | 0.90-0.95 | 0.95-1 |
|---|---:|---:|---:|---:|
| forced | 0.69 | 0.74 | 0.80 | 0.96 |
| sampled, seed 1 | 0.58 | 0.65 | 0.70 | 0.94 |
| sampled, seed 2 | 0.59 | 0.62 | 0.68 | 0.94 |

Sampling keeps fewer of the middling drafts. The top probability is fixed before the draw, but
the kept rate depends on how much of q's mass the target shares, and at temperature 1.0 that is
spread wider. A higher threshold might suit sampled requests. The gain at 0.8 is already positive
on every corpus, so one threshold is kept.

## Simulator (`logs/round-sim.txt`)

`bench/round_sim.py` was run on sw153's spec 7 rounds, with the cost fit taken from sw153's arms and
this window's confident-prefix arms. Its grid now goes to 0.95.
- **P = 0.8 against 0.9 with early stop:** within 1.5% on every corpus (agent −0.2%, code +0.5%,
  reasoning −1.5%, tools +1.3%). That is inside the model's error. It overpredicts the
  early-stop arms by 1.9-5.6% (agent: model 133.2, measured 126.1), for the reason sw153 gives.
- **0.6 against 0.8:** the model ranks them right on three corpora and calls reasoning a tie
  (measured: 0.8 ahead by 0.6%).
- **The oracle**, which verifies exactly the drafts the target will keep plus one, is within 1.5%
  of P = 0.8 on code, tools and agent in the model. Choosing the depth has little left to give
  there. Reasoning is the exception, at 167.9 against 157.2. The rest has to come from the cost
  of a round: the verify window and the CPU expert misses.

## Gates (`logs/w1/`)

- ctest with the GPU tests: 22 of 22.
- Engine smoke: MTP spec 2, P = 0.8 with early stop (sampled requests included), `--reuse`: all
  pass.
- Forced replays: every token came back as sent in every arm. Sampled runs write their own text by
  design.
- No KLD run: nothing here changes the target's logits. The early stop only skips drafts the
  rule would not have verified.

## Method (`w1.sh`, one window, 01:20-03:29)

Build: `qwen4-35b` at 0e8e871 (sw153) plus this change. Flash-Next GSQ-RCO Q2_0 with the Q8_0 MTP
head and the draft vocab, as the live server. `spec_replay.py` on sw150's traces, which are not
committed. One engine process per run under `MemoryMax=56G` with the sw138 watchdog, and
`FLASHRT_ROUND_LOG=1` throughout. Order: spec2 cum80e cum60e cum80all spec3 sspec2:1 scum80e:1
scum80e:2 sspec2:2 spec3 cum80all cum60e cum80e spec2. The replay files are gzipped, and the
scripts read them as they are.

## Engine change

- `MtpHead::draft_chain(row, pos, k, tops, stop)` (`arch/qwen4exp/mtp.cu`): with `stop > 0`, the
  chain launches one step at a time. It multiplies the steps' top probabilities and stops after
  the first step whose product falls below `stop`. That step is kept, because the rule verifies at
  least one draft. It returns the drafts made.
- `engine/session.cpp`: `--spec-stop` passes the threshold to the chain, and the verified prefix is
  chosen as before. `FLASHRT_STOP_DRAFT_ALL=1` drafts all K (sw153's behaviour) for A/B runs.

## Next

- Deploy `--spec 7 --spec-stop 0.8` to the live server.
- A per-request threshold for sampled requests (from the calibration above). The simulator needs
  a sampled spec 7 source first.
- The draft chain's per-step host sync could become a device-side loop with a conditional graph
  node. That is worth ≤ 0.1 ms per draft.
