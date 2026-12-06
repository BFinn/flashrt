# sw137: Qwen4-35B-A3B decode, kernel fusion (2026-12-06)

The owner's question after sw136 was whether hand-written assembly would pay. The profile said no
(the big weight readers run at 65-94% of the 5080's bandwidth; most lost time was in 1-4 us
kernels and the gaps between them), so this pass fused kernels instead. Same model, box and inputs
as sw134-sw136 (UD-IQ4_XS, RTX 5080 16 GB, `$BENCH/sw134/wiki.ids.txt`). Every GPU run was in a
`take_gpu` window. Base = 5fdafda (a worktree build, `final.sh`'s `BASE`); new = this commit.

**Result: plain decode 152.8 -> 182.5 tok/s (+19.4%) at 2K, 162.4 -> 183.8 (+13%) at 32K; MTP
spec 2 +4.5%; every change bit-exact (KLD 0.016944 decode, verify windows and 0.016841 prefill,
the same to the last digit); 1,286 -> 697 kernels per token.**

## Results (`final.sh`, `final.out`, `f-*.log`)

Interleaved, `fr_bench --n-prompt N --prefill-chunk auto --gen 128 --kv q8`, tok/s per window:

| | base (5fdafda) | new | |
|---|---|---|---|
| 2K, 3 rounds x 3 windows | 152.07-153.76 (mean 152.8) | 181.43-183.25 (mean 182.5) | +19.4% |
| 2K, MTP spec 2 (Q8_0 head), 2 x 3 | 211.3 / 194.0 / 215.3, 211.2 / 193.7 / 215.3 (mean 206.8) | 221.2 / 202.7 / 224.7, 220.7 / 202.5 / 225.2 (mean 216.1) | +4.5% |
| 32K (cold prefill, then decode), 2 x 2 | 161.5-163.0 (mean 162.4) | 181.9-184.5 (mean 183.8) | +13% |
| prefill 32K | 7,541-7,551 tok/s | 7,534-7,554 tok/s | unchanged |

- **KLD** (`fr_kld ... kl8k-f16.bin --ctx 8192 --chunks 2`): decode path (`--fast`) 0.016944
  (`kld-fin.log`), verify windows (`--window 3`) 0.016944 (`f-kld-win3-new.log`), prefill path
  (`--prefill-chunk 8192`) 0.016841 on both builds (`f-kld-prefill-*.log`). All equal sw135/sw136
  to the last digit: the greedy text, the expert-cache swaps (20/40/61) and the hit rates are the
  base's too.
- **Flash-Next** (`fn.sh`, `fn-*.log`): KLD 0.008510 on both builds; decode 117.8 -> 120.4 tok/s
  (+2.2%, 2 rounds). The rank-320 hc path is as before; it gains the folded combine, the fused GDN
  norm, attention and selection changes.
- **Checks** (`checks-b.out`): engine_smoke plain, MTP and `--reuse` pass; repro3 passes; server_smoke
  (head, 64K context) all checks pass; ctest 21 of 21 (GPU tests with Flash-Next's GGUF).
  `engine_smoke --faults` fails its 0.001 tolerance with KL 0.4618, sw136's open item unchanged.
- **Run-to-run spread:** a process sometimes decodes ~5% faster for its whole life (190-194 tok/s
  in some runs of the same binary); clocks (`clk.csv`: 2,820 MHz SM, 14,801 MHz memory in both
  modes) and the PLE wait (`var-*.log`) do not explain it. Hence interleaved rounds for every claim.

## What changed (per token at 2K; `prof-base-*.txt`, `prof-new-*.txt`: nsys, 64 tokens)

| | base | new |
|---|---:|---:|
| kernels per token | 1,286 | 697 |
| kernel time per token (nsys) | 5.91 ms | 5.49 ms |
| quantize_q8_1 launches | 201 | 50 |

1. **hc mix at rank 256.** The v2 up kernel and the combine fold were rank-320 only; Qwen4 (rank 256)
   took the v1 up kernel plus a separate `k_hc_combine`. Generalised (`NCH` = rank / 64); the down
   kernel takes one row per warp when two would leave SMs idle (132 blocks, not 68). +6.5% alone.
2. **Decode defers each layer's combine** into the next layer's down kernel (prefill already did):
   40 `k_hc_combine` per token gone.
3. **MoE routing in one launch** (`k_router_route`): the F32 router and the shared gate row, one
   row per 4 warps with `mul_mat_vec_f`'s summation order emulated, and the routing in the last
   block to finish (one warp per token: top-8 by argmax rounds, the softmax sums in the block
   kernel's order). **Routing records stay on the GPU** (`lazy_routes`): with every miss read over
   PCIe there is nothing for the miss server to do, so the per-layer system-scope flag and the
   mailbox writes are gone; one copy to the host after the last layer.
4. **The shared expert rides in the routed-expert launches** (`moe_ggml::hits_shared`), its Q8_0
   dots summed in MMVQ's order (4 or 2 virtual warps per row in one warp), so its output is the
   separate launches' bit for bit. One quantization of x for both. (A first version used the
   routed row dot: same arithmetic to 7e-8 relative, but the decode KLD moved to 0.017711, see
   below.)
5. **GDN:** `k_gdn_conv_ab` = the conv + the alpha/beta Q8_0 products (MMVQ order) + the gates, on
   the Q8_1 x the qkv product left (one quantize, two products and the gates kernel gone); it also
   prefetches ssm_out's weights into L2. `k_gdn_delta_norm` = the delta rule, then in the last of a
   head's 4 blocks the gated RMS norm and ssm_out's Q8_1 (ggml's fast-math division via
   `div.approx.ftz` in PTX, so bit-exact).
6. **The hc up kernel writes its output's Q8_1** (last of the 4 blocks of each 32-column group); the
   next product takes it (`BlockScratch::q8_of`, one use).
7. **Attention** (`k_attn_part`): K rows and all V values loaded before use, exponentials in
   parallel, sums in their order (16 -> 14.3 us). **Index selection**: up to 2,048 blocks (8K
   positions) one CTA selects alone, without the cluster's 8 barriers (14.4 -> 5.7 us).

Kill switches for A/B (all default on): `FLASHRT_SH_UNFUSED=1`, `FLASHRT_ROUTER_UNFUSED=1`,
`FLASHRT_GDN_UNFUSED=1`, `FLASHRT_GDN_PF=0`, `FLASHRT_DECODE_COMBINE=0`, `FLASHRT_HC_Q8=0`.

## Tried and dropped

- **One persistent hc kernel** (down, grid barrier, up; bit-exact once the inject read moved before
  the barrier): 170 vs 181 tok/s (`ab-hcone-*.log`). 130 blocks doing two up units each serialise
  what 256 blocks did in parallel. Removed.
- **h's Q8_1 from the gate/up kernel** (last-block per 32 rows): every block's fence cost more than
  the saved launch, -1 tok/s (`ab-qf-*.log`). Removed. The hc output's Q8_1 (item 6) is +0.7.
- **Unrolled alpha/beta loads**: no faster, and a different FMA contraction moved the KLD
  (`kld-g2u.log`, 0.017620). Reverted to the exact loop.
- The L2 prefetch of ssm_out is about neutral (`ab-pf-*.log`: +0.5 tok/s); kept.

## KLD sensitivity

This KLD (2 chunks of 8K, teacher-forced) moves visibly with rounding-level changes: the shared
expert through the routed row dot (7e-8 relative difference per layer, checked layer by layer)
gave 0.017711, the unrolled alpha/beta 0.017620, and sw136's chunk sizes 0.0168-0.0185. A near-tie
flips one expert choice and the recurrent state carries it on. So this pass kept every change
exact rather than argue about noise.

## Open

- The n-gram (PLE) rows come from the SSD each token: ready ~185 us after the step starts, about
  85 us of GPU idle per token (`FLASHRT_PLE_STATS` measurement, not kept). The table in RAM would
  remove it.
- hc mix still ~10 us per call (4 MB of weights: ~400 GB/s); the router 7.3 us (2 MB F32); attention
  partials 14 us at 2K.
- The persistent-kernel and prefetch results suggest the next step is cross-kernel overlap
  (programmatic dependent launch with weight prefetch before the wait) rather than more fusion.
