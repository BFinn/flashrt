# sw152: fused hc mix and GDN kernels for 5-8 token verify windows, Qwen3.8-Flash-Next (2026-12-13)

sw151 found a step in the round cost. Going from 3 to 4 drafts cost ~7 ms per round; every other
draft cost ~4 ms. The cause: the fused hc mix (`hc.cu`) and the fused GDN kernel (`gdn.cu`) only
took verify windows of up to 4 tokens. Above that, the hc mix dequantized its Q8P down weight to BF16
on every call, twice per layer, and GDN took the multi-launch path. Both kernels are already
templates on the token count. The block-level limit is 8 tokens: `k_hc_up_mix2` writes `xq` per
warp, with 8 warps. This change instantiates T = 5..8 and raises the dispatch limit to 8.
`FLASHRT_WIN_FUSED8=0` restores the old limit in the same build, which gives an A/B within one
build.

**Result: the step is gone. At 4 drafts, rounds are 3.2-3.4 ms faster on every corpus, for
+10.7% to +12.8% tok/s at the same acceptance. Round cost is now linear: ms/round ≈ 11.3 + 3.9 K
on code, agent and reasoning, and 11.7 + 5.3 K on tools. Code at 5 drafts reaches 181.6 tok/s.
That is +4.5% over spec 3 and +13.6% over the live spec 2. sw151 predicted ~179. Adaptive depth up
to 5 now matches or beats fixed spec 3 everywhere except tools (−0.3%). Against sw151's spec 2 it
is +13.7% on code and +1.8% on tools, but −2.7% on agent and −0.6% on reasoning.**

## Kernel A/B (same build, same process type, 2 runs each, interleaved)

| Corpus | spec 4, fused ≤ 8 | spec 4, fused ≤ 4 (old) | tok/s | ms/round | tokens/round |
|---|---:|---:|---:|---:|---|
| code | 179.1 | 159.0 | **+12.6%** | 25.95 vs 29.28 | 4.676 / 4.682 |
| tools | 130.1 | 117.5 | **+10.7%** | 32.03 vs 35.39 | 4.187 / 4.175 |
| agent | 110.0 | 97.8 | **+12.5%** | 26.23 vs 29.46 | 2.895 / 2.890 |
| reasoning | 139.9 | 124.0 | **+12.8%** | 25.13 vs 28.40 | 3.516 / 3.521 |

The old-limit arm reproduces sw151's spec 4 within 0.1 tok/s on every corpus (159.1 / 117.6 /
97.8 / 123.9). Tokens per round are the same within run-to-run noise. Teacher forcing makes the
acceptance a property of the traces, not of the kernel.

## All arms (`logs/w1/spec-sum.txt`)

Decode tok/s. Spec 4 and both adaptive arms: mean of 2 runs, which agree within 1.8 tok/s (most
within 0.5). Spec 3 and spec 5: one run each. Spec 2 is from sw151, the previous window, same
traces. The kernel change does not touch spec 2, whose 3-token window was already fused.

| Corpus | spec 2 (sw151, live) | spec 3 | spec 4 | spec 5 | adapt ≤ 5 | adapt ≤ 5, cost 0.5 | adapt vs spec 2 | adapt vs spec 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 159.8 | 173.7 | 179.1 | 181.6 | 181.7 | **182.2** | +13.7% | +4.6% |
| tools | 129.6 | **132.3** | 130.1 | 126.8 | 131.9 | 132.2 | +1.8% | −0.3% |
| agent | **125.8** | 119.7 | 110.0 | 100.8 | 122.4 | 121.6 | −2.7% | +2.3% |
| reasoning | **147.2** | 146.0 | 139.9 | 132.8 | 146.3 | 146.3 | −0.6% | +0.2% |

ms per round, spec 3 → 4 → 5: code 22.01 → 25.95 → 29.73 (+3.9, +3.8). tools 26.63 → 32.03 →
37.19 (+5.4, +5.2). agent 22.28 → 26.23 → 30.13. reasoning 21.32 → 25.13 → 28.87. sw151's
+7 ms step from 3 to 4 is gone.

Rounds by chosen depth, adaptive at cost 0.38 (depth 1 / 2 / 3 / 4 / 5):

| Corpus | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| code | 0 | 0 | 115 | 95 | 1,100 |
| tools | 88 | 449 | 497 | 293 | 1,202 |
| agent | 373 | 1,279 | 64 | 28 | 6 |
| reasoning | 86 | 2,152 | 2,590 | 256 | 0 |

- **Code:** the controller goes deep, and that is right: 5 drafts is the best fixed depth.
- **Agent:** it mostly drafts 2, like spec 2, but 22% of its rounds draft only 1. It reaches 2.232
  tokens per round, against spec 2's 2.318, at about the same round cost (18.21 vs 18.40 ms). The
  acceptance it averages over is too coarse for this corpus. Some contexts accept long runs and
  others accept nothing, and a 1/32 average of past rounds can't tell which one the next round is
  in.
- **Cost 0.5 vs 0.38:** within 0.5% everywhere. The fitted per-draft cost is b/a = 0.34-0.35 on
  code, agent and reasoning, and 0.45 on tools. The fixed 0.38 is close enough that learning it
  online (sw153's `--spec-cost auto`) can gain little on these corpora.

## Quality gate: KLD on Flash-Next verify windows (`logs/w1/kld-*.log`)

`fr_kld … --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --window W`, against the F16 reference:

| Window | Path | KLD mean | p99 | max |
|---|---|---:|---:|---:|
| 6 | fused (new) | 0.008840 | 0.1155 | 0.392 |
| 6 | old (BF16 dequant, multi-launch GDN) | 0.008971 | 0.1164 | 0.651 |
| 3 | fused, untouched by this change | 0.008692 | 0.1102 | 0.596 |

Window 3 matches sw147's 0.008692 exactly. The new window-6 path is slightly closer to the
reference than the old one. It reads the Q8 weights natively instead of a BF16 copy. Passes.

## Gates (`logs/w1/`)

- ctest with the GPU tests: 21 of 22. `hc_decode` aborted with "launch_pdl: invalid argument"
  at Qwen4-35B-A3B's shape (n = 2048) at T = 6. There, the dynamic shared memory is exactly
  48 KiB (6 × 2048 × 4). The 96 KiB opt-in was only set above 48 KiB, and the kernels' static
  arrays push the total over the default limit. Flash-Next (n = 2560) is above 48 KiB at every
  T ≥ 5, so its runs here are unaffected. Fix in this commit: always set the opt-in (`hc.cu`). Not
  yet re-run on the GPU; sw153's gates run `test_hc_decode` first. Without the fix, Qwen4 at
  spec ≥ 5 would hit it. Before this change Qwen4 never ran the fused path at T > 4.
- Engine smoke: plain, MTP spec 2, MTP spec 5 adaptive, `--reuse`: all pass.
- Replays: every forced token came back as sent (the `match` field equals `generated` in every
  record).

## Method (`w1.sh`, one window, 21:26-23:09)

Build: `qwen4-35b` at 08a726c plus this change, without the shared-memory fix above. Flash-Next
GSQ-RCO Q2_0 with the Q8_0 MTP head and the draft vocab, as the live server. `spec_replay.py`
forced on sw150's traces (not committed: they are model outputs on the owner's prompts). One engine
process per run under `MemoryMax=56G` and the sw138 watchdog. Order: spec4f spec4o spec5f
adapt5 adapt5c50 spec3 adapt5c50 adapt5 spec4o spec4f.

## Next

- Agent-shaped traffic (the live server's mix) is where adaptive depth still loses to spec 2.
  The average of past rounds is the wrong signal there. The next controller decides per round
  from the draft head's own confidence. Draft up to K, then verify only the prefix whose drafts
  were confident. That uses only draft-side information, so sampled decoding stays exact.
- Deployment: the case for raising the live server above spec 2 rests on code and tools. It needs
  an agent-safe controller first, and spec 2 in the same window.
