# sw143: the hc mix is latency, not weights; the GDN conv and delta rule in one launch (2026-12-07)

Same model, box and inputs as sw134-sw142. The largest remaining item was the hc mix (~960 us a
token, sw140). This pass first measures what its time is, then turns to the next exact fusion.

**Result: the GDN layer's conv, alpha / beta products and delta rule run as one launch at
one-token decode (`k_gdn_fused`): +1.22% at 2K (201.84 against 199.41 tok/s), +1.14% at 32K,
bit-exact.** The hc mix's time is ~88% latency chain. Its weight reads take ~1.4 of ~11.8 us per
mix, which is why prefetching them could not help (sw140).

## The hc mix with its weights in L2 (`probe.sh`, `logs/probe.out`, `logs/sum-p*.txt`)

A timing-only probe (`FLASHRT_HC_PROBE=1` in a throwaway build, outputs wrong) gave every layer
layer 0's hc weights, so they stay in L2. nsys, 64 tokens at 2K, advance per call:

| | real weights | weights in L2 |
|---|---:|---:|
| `k_hc_down2` | 5.82 us | 5.20 us |
| `k_hc_up_mix2` | 5.98 us | 5.24 us |

The rest is the kernels' dependent steps after their wait: L2 round trips for the partials, `xn`,
the residual and the Q8 epilogue's atomic, plus barriers and the kernel boundary.

- **Tried, slower:** issuing all of the up kernel's post-wait loads together (partials, `xn`,
  `cout`, `wvb`, `xres`) to save a round trip. −0.74% (200.28 against 201.77, `logs/w2.out`),
  probably register pressure under its 64-register cap (one wave).

## Kept: `k_gdn_fused` (`arch/qwen4exp/gdn.cu`)

At decode a GDN layer ran `k_gdn_conv_ab` (80 blocks: the depthwise conv of 8,192 channels, the
q / k L2 norms, the alpha / beta Q8_0 products and gates; 7.9 us advance), then
`k_gdn_delta_norm` (32 heads x 4 column blocks). Each delta block needs only its own channels: its
key group's q and k (256) and its 32 v columns. `k_gdn_fused` computes those itself:

- **Bit for bit.** Warps 0-3 / 4-7 are the conv kernel's 128-thread norm blocks for q / k: the same
  butterflies, and `block_sum`'s second stage reduces to `(w0 + w2) + (w1 + w3)`. Warp 0 does the v
  columns. Warps 1 and 2 do alpha and beta in conv_ab's MMVQ order, with the same
  `p += d0 * d1 * sumi` expression (its contraction included). Then the delta rule and the gated-norm
  epilogue as `k_gdn_delta_norm`.
- **Loads before the dependent wait:** everything no kernel of the step writes. That's the conv
  weights and history, the alpha / beta rows and biases, and the recurrent state S (written by the
  previous step). After the wait only `qkv` and x's Q8_1, in one round trip.
- **The conv history** of a key group's q / k channels is read by its 2 heads x 4 blocks. The last
  of the 8 to finish writes it (counter `g_gdn_hist_ctr`), so no reader sees the new values. The v
  history has one owner per block.
- **ssm_out's Q8_1 input** goes after x's in `scratch.q8`: other blocks still read x's while a
  head's last block writes it.
- One token, outside windows, Qwen4's shape (2,048-wide input, conv 4). Flash-Next (2,560) keeps
  the two kernels. `FLASHRT_GDN_FUSED=0` turns it off.

The first version (`logs/w3.out`) loaded everything after the wait and ran the two 2,048-long
alpha / beta dots as loops of dependent loads in one warp each: −0.46% though exact. With the
loads before the wait and the dot loops unrolled: +1.3%. ptxas: 80 registers, no stack, no spills.

## Results (window 4: `w4.sh`, `logs/w4.out`, `logs/f/`, the build as committed)

In one process, windows alternating (`fr_bench --exp-ab` with `FLASHRT_Q8V_QKV=0`, so only this
toggles), both orders:

| | one launch | two | |
|---|---:|---:|---:|
| Qwen4 2K, 3 runs x 8 windows x 2 orders | 201.84 | 199.41 | **+1.22%** (every one of 24 pairs) |
| Qwen4 32K, 4 windows x 2 orders | 195.39 | 193.19 | +1.14% |
| MTP spec 2, by window position | | | +0.0% (verify windows are 3 tokens: the two kernels) |

- **Exact:** the same tokens with and without (`f/tok*.log`). KLD 0.016944 on the decode path and
  on verify windows. Flash-Next: same tokens, 0.008510 (it does not take the path).
- **Checks** (`checks.sh`, `logs/checks.out`, `logs/g/`): ctest with the GPU tests 22 of 22; engine
  smoke plain, MTP and `--reuse` pass; server smoke under `MemoryMax=56G` passes; peak memory
  pressure 0.0%.

## Next

- The same fusion for MTP's 3-token verify windows. It needs the window buffers the rewind reads
  (qkv, conv, gates).
- The same pre-wait loads elsewhere: state written by earlier steps (QSA's pooled index keys, the
  KV of earlier positions where the cells are known).
