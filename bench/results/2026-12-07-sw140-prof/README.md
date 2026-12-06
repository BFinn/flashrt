# sw140: the profile after sw139, the MTP drafter's trimmed head, one GDN input product (2026-12-07)

The owner's items after sw139: the MTP path's kernels (draft head, verify windows) and the hc mix,
profiling first and going to assembly only if a compute-bound loop shows up. Same model, box and
inputs as sw134-sw139 (Qwen4-35B-A3B UD-IQ4_XS, RTX 5080 16 GB, `$BENCH/sw134/wiki.ids.txt`), GPU
runs in `take_gpu` windows with sw138's watchdog.

**Result:**

- **fr_bench's MTP drafter never used its trimmed head** (`MtpHead::set_vocab` cleared the
  vocabulary it had just set). Fixed: MTP spec 2 in fr_bench goes from 231.4 to 256.4 tok/s
  (+10.8%), with the same drafts, acceptance and tokens. The engine and server were not affected:
  they reserve the head first (`session.cpp`).
- **The GDN decode's qkv and gate products are now one product** (the GGUF's fused
  `attn_qkv_gate`): +0.9% at 2K (199.5 against 197.6 tok/s) and at 32K. Bit-exact.
- **No kernel is instruction-bound, so assembly has nothing to win.** The time goes to memory
  latency and kernel boundaries: on average a token reads ~2.65 GB at ~525 GB/s, against a
  ~900 GB/s practical peak.
- **Three ways to feed the memory system better were all slower, and are not kept:** L2
  prefetch of the hc weights ahead (−2.0%), several rows per warp in the MoE kernels (−0.7 to
  −2.4%), and a different prefetch eviction hint (no change).

## The profile (`prof.sh`; `prof-*-summary.txt`, `prof-plain-token.txt`; `ksum.py`, `seq.py`)

nsys timelines (GPU counters are admin-only on <host>), 64 decode tokens at 2K, PDL on. With
dependent launches, a kernel's duration includes the time it waits for its predecessor. So
`ksum.py` charges each kernel its **advance** instead: how far it moves the latest kernel end.
The advances sum to the token's GPU time. Per token, plain decode (`prof-plain-summary.txt`):

| kernel | calls | advance per call | weights per call | effective | per token |
|---|---:|---:|---:|---:|---:|
| `mg::k_gate_up_sh` (8 experts + shared, gate and up) | 40 | 17.7 us | 11.1 MB | 630 GB/s | 708 us |
| `mul_mat_vec_q` g8192 (GDN qkv, QSA q) | 40 | 15.8 us | 11.5-17.8 MB | ~850 GB/s | 634 us |
| `k_hc_up_mix2` | 81 | 6.0 us | 1.7 MB (Q6_K) | 290 GB/s | 482 us |
| `k_hc_down2` | 80 | 6.0 us | 2.3 MB (Q8_0) | 380 GB/s | 479 us |
| LM head (Q6_K) | 1 | 461 us | 417 MB | 905 GB/s | 461 us |
| `mul_mat_vec_q` g2048 (ssm_out, attn_output) | 40 | 9.7 us | 8.9 MB | ~920 GB/s (part L2) | 388 us |
| `mg::k_down_sh` | 40 | 8.7 us | 5.8 MB | 670 GB/s | 350 us |
| `mul_mat_vec_q` g4096 (GDN gate z) | 30 | 8.3 us | 5.8 MB | 700 GB/s | 247 us |
| `k_gdn_conv_ab` (prefetches ssm_out) | 30 | 7.9 us | small | latency | 238 us |
| `k_router_route` (F32) | 40 | 5.8 us | 2.1 MB | 365 GB/s | 231 us |
| `k_attn_part` | 10 | 14.5 us | KV | latency | 145 us |
| `k_gdn_delta_norm` | 30 | 4.4 us | state | latency | 131 us |
| everything else (~470 small launches) | | | | | ~575 us |

- **Instructions are not the limit.** The heaviest arithmetic, the routed experts' gate and up
  products, is ~19M multiply-adds per token. With IQ4_XS's table lookups that's ~0.6M
  warp-instructions, under 1 us of issue on this GPU, against the 17.7 us the kernel takes. The
  hc mix's dot products are smaller still. Hand-written SASS or PTX would shave instructions
  from loops that wait on memory.
- **The loss is the latency-bound chain.** Per GDN layer ~53 MB of weights are ~55 us of
  bandwidth, but the layer takes ~107 us. The hc mix (two dependent kernels, ~12 us for 4 MB),
  the conv / delta / router kernels and the MoE products' ramp and tail make up the rest.
- **Host launches cost nothing.** Node-level nsys tracing made the post-PLE graph's
  `cudaGraphLaunch` take ~400 us, leaving a 268 us GPU gap in every traced token
  (`prof-plain-token.txt`). Timed in fr_bench without a profiler, the launches take 2.3 + 4.7 us
  of host time per token (`launch-r*.log`, new `graph launch` field), and the GPU waits for
  neither. Graph-level tracing: 34.9 us (`prof-graph.log`).
- **MTP spec 2** (`prof-mtp-summary.txt`): a verify window of 3 tokens costs ~1.47 plain steps.
  The extra is mostly MoE bytes: three tokens route to ~18-20 distinct experts. `k_down_sh`
  21.8 us and `k_gate_up_sh` 29.9 us per call, against 8.7 and 17.7. The window runs the same
  (dependent) kernels as a plain step. The draft head's step was 671 us, 464 us of it the full
  248,320-row LM head plus a 38 us top-1 scan over it: the bug below.

## Fixed: the drafter's trimmed head in fr_bench (`arch/qwen4exp/mtp.cu`)

`set_vocab` stored the ids, then called `reserve_vocab`. That call allocates the trimmed head on
first use, and clears the ids. The head's rows were gathered but never used, so every draft step
multiplied the full LM head (since c7066f0). The engine calls `reserve_vocab(65536)` at start,
which makes the later reserve a no-op, so the server always drafted from the trimmed head.
`set_vocab` now reserves first.

fr_bench MTP spec 2 at 2K, base binary against the fix, alternating processes, 3 rounds x 6
windows (`mtp-{base,new}-r*.log`): **231.42 → 256.38 tok/s (+10.8%)**. Every round has 375
rounds, 2.056 tokens per round and acceptance 23.7 / 46.9 / 29.3%, and emits the same tokens: the
trimmed head's argmax equals the full head's here.

## Kept: one product for the GDN layer's qkv and gate (`arch/qwen4exp/gdn.cu`)

The GGUF stores `attn_qkv_gate` as one tensor; the loader splits it into qkv (8,192 rows) and z
(4,096 rows) views of the same memory. At decode (one token, no window), the two products are now
one: 12,288 rows of the fused tensor into scratch with z right after qkv. MMVQ's layout depends
on the token count, not the row count, so every row's dot is the separate launches' bit for bit.
One launch and one bandwidth tail fewer per GDN layer. `FLASHRT_QKVZ=0` keeps the two products.

In one process, windows alternating (`fr_bench --exp-ab`, new: flips `exp_arm()` in
`kernels/cuda/pdl.h`), both orders (`qkvz-*.log`):

| | merged | two products | |
|---|---:|---:|---:|
| 2K, 3 runs x 8 windows x 2 orders | 199.46 | 197.64 | **+0.92%** (every one of 24 pairs) |
| 32K, 4 windows x 2 orders | 193.08 | 191.44 | +0.86% |

The same 3 x 128 tokens with and without (`qkvz-tok*.log`). Decode-path KLD 0.016944
(`qkvz-kld-dec.log`), sw137-sw139's to the last digit.

Flash-Next (window 8, `w8.sh`): the same tokens with and without (`fn-tok*.log`), KLD 0.008510 as
sw137-sw139 (`fn-kld.log`); decode neutral compared by window position across both orders
(`qkvz-fn*.log`: 120.8 / 121.8 / 121.2 against 120.5 / 121.5 / 122.9, and 123.6 / 125.4 / 127.1
against 123.7 / 125.0 / 127.3).

## Tried and dropped

All in one process with windows alternating, both orders unless noted:

- **L2 prefetch of the hc mix weights a few kernels ahead.** Latency-bound kernels issued
  prefetches for the next hc mix's down, inject and up weights (3.9 MB): the GDN delta kernel
  and attention for the FFN mix, the router for the next layer's attention mix. Each issued them
  after its own wait. All three sites: **193.76 against 197.68 (−2.0%)**; MTP −1.0%. Per site
  (`site*.log`): GDN −1.0%, attention −0.3%, router −1.2%. The same with `evict_normal` hints
  everywhere: −2.1%. This repeats sw137's finding (its ssm_out prefetch was neutral): extra
  traffic in the "idle" windows delays the latency-critical loads more than it saves.
- **Eviction hint of the existing prefetches** (sw137/sw139's `evict_last` against
  `evict_normal`, two builds alternating, 3 rounds): 197.59 against 197.32. No difference; kept as
  is.
- **Several rows per warp in `k_down_sh` / `k_gate_up_sh`**, so a warp keeps more loads in flight
  and the launch fits in one wave. Bit-exact (KLD 0.016944 on both paths, `moe-kld-*.log`) but
  slower: down 2 rows −0.7%, down 4 rows −1.9%, gate 2 + down 4 −2.4% (`moe-*.log`). It was +0.3%
  on MTP's 3-token windows. More, smaller warps beat fewer, larger ones here.

## What is left (per token at 2K, from the table)

- **The hc mix: ~960 us for ~320 MB.** Prefetching it ahead and the persistent kernel (sw137)
  both lost, so what is left is its own critical path: the wait release, the partials' reads,
  the q8 epilogue's atomics.
- **The QSA layer's q, k and v products: three launches of one input.** These are separate
  tensors in the GGUF. A Q8_0 multi-matrix product in MMVQ's summation order
  (`row_dot_mmvq_q8_0`, as the shared expert already uses) would merge them, ~0.5-1%.
- **The MoE products' ramp and tail at 630-670 GB/s.**
- The draft head's MoE and shared expert as the target's fused kernels: ~0.3% of an MTP round,
  low.

## Checks (`checks.sh`, `logs/checks.out`, `logs/g/`: the build as committed)

- ctest with the GPU tests (`FLASHRT_TEST_MODEL` = Flash-Next's GGUF): 22 of 22 pass.
- `engine_smoke.py` plain, MTP (spec 2) and `--reuse --n 9000`: all pass.
- `server_smoke.py` against flashrt-server under `MemoryMax=56G`: all checks pass ("PLE table in
  RAM (10.73 GiB, 1.6 s)", experts registered in 3.4 s).
- Memory pressure through the window: peak 1.2% (ctest's Flash-Next loads), 0.0% for the smokes
  and the server.

## Windows

| window | script | what |
|---|---|---|
| 1 | `prof.sh`, `logs/prof.out` | nsys: plain, MTP spec 2, plain without PDL |
| 2 | `w2.sh`, `logs/w2.out` | launch timing; graph-level nsys; MTP base against the vocabulary fix |
| 3 | `w3.sh`, `logs/w3.out` | L2 ahead, plain and MTP |
| 4 | `w4.sh`, `logs/w4.out` | L2 ahead per site; the eviction hint (builds `fr_bench.evlast` / `.evnorm`) |
| 5 | `w5.sh`, `logs/w5.out` | MoE rows per warp; its KLD |
| 6 | `w6.sh`, `logs/w6.out` | the merged qkv + gate product: A/B, tokens, KLD |
| 7 | `checks.sh`, `logs/checks.out` | the checks |
| 8 | `w8.sh`, `logs/w8.out` | Flash-Next with the merged product |

The flags of windows 3-5 (`--pf-ab`, `FLASHRT_L2_AHEAD*`, `--moe-ab`, `FLASHRT_MOE_*`) went with the
dropped code; `--exp-ab` is their general form.
