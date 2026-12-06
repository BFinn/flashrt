# sw139: programmatic dependent launches across the decode chain; the expert arena in 4 KiB pages (2026-12-06)

The second half of the owner's item after sw138: the slow kernels. sw137's profile left most of
the lost time at kernel boundaries: each small kernel waits for the previous one to finish,
then ramps up its loads. This pass makes the decode chain's kernels **programmatic dependent
launches** (PDL): each kernel lets the next one start early, and the next one issues what does
not depend on its predecessor (weights into registers, or L2 prefetches) before it waits. The
arithmetic is untouched, so everything stays bit-exact. Same model, box and inputs as
sw134-sw138; GPU runs in `take_gpu` windows with sw138's watchdog beside them.

**Result: Qwen4 decode +3.2% at 2K (197.5 against 191.4 tok/s, one process, both window
orders), +2.5% at 32K, MTP spec 2 +0.6%; Flash-Next +1.6%. KLD unchanged on every path
(0.016944 decode and verify windows, 0.016841 prefill, Flash-Next 0.008510). And the expert
arena now uses 4 KiB pages: Flash-Next's start took memory pressure to ~50% (systemd-oomd acts
at 60% held 20 s), now 0.0%, with decode no slower.**

## Results

All in one process: `fr_bench --pdl-ab` alternates windows between dependent launches on and
plain launches (the graphs are captured again at each switch); `--ab-swap` gives the other
order, since a window's position carries its own speed (text, draft acceptance, and on
Flash-Next the adaptive expert cache warming over the run). tok/s:

| | PDL on | PDL off | |
|---|---:|---:|---:|
| Qwen4, 2K, 6 runs x 8 windows (`pdl-r*.log`) | 197.49 | 191.36 | **+3.2%** |
| the same without each arm's first window | 197.83 | 192.74 | +2.6% |
| Qwen4, MTP spec 2, 2 runs x 6 windows, both orders, by position (`mtp-r*.log`) | 230.86 | 229.41 | +0.6% |
| Qwen4, 32K, 2 runs x 4 windows (`32k*.log`) | 191.54 | 186.95 | +2.5% |
| Flash-Next, 2K, 2 runs x 6 windows, both orders, by position (`f/fn-r*.log`) | 123.47 | 121.53 | +1.6% |

- The first PDL-off window of every Qwen4 run is ~187 (the later ones 192-194), in either order;
  the second row leaves the first window of each arm out.
- Flash-Next with PDL on first only (window d, `d/fn-pdl-r*.log`; window e, `e/fn-m*.log`)
  looked 1.5% *slower*, and leaving out any one kernel family (`FLASHRT_PDL_MASK`) did not change
  that. Both orders (window f) showed it was position: Flash-Next's later windows are faster
  (its adaptive cache warms), and PDL-off always had the later ones.
- **KLD** (`kld-*.log`, `d/fn-kld.log`): Qwen4 decode path 0.016944, verify windows 0.016944,
  prefill path 0.016841; Flash-Next 0.008510. All equal to sw137/sw138 to the last digit.
- **sw138's PLE A/B in the other order** (`ple-swap-r*.log`: SSD windows first): RAM 198.0, SSD
  193.8, +2.2% (sw138: +2.0%). **32K prefill with the table in RAM:** 8,029 and 8,033 tok/s
  (sw138's single run: 8,046; from the SSD 7,525).

## What launches as a dependent (`kernels/cuda/pdl.cuh`)

| kernel | before its wait | family (`FLASHRT_PDL_MASK`) |
|---|---|---|
| `k_hc_down2` | its down/inject weights into registers (it already did; now before the wait) | 1 |
| `k_hc_up_mix2` | (already a dependent, sw75); now also triggers its successor at once | - |
| `k_gdn_conv_ab` | the L2 prefetch of ssm_out's weights | 2 |
| `k_gdn_delta_norm` | its block's recurrent state into L2 | 2 |
| `k_moe_combine_db` | nothing (hides the launch) | 4 |
| QSA: `k_norm_rope`, `k_quant_q8`, `k_idx_pool`, `k_idx_ring`, `k_idx_scores128`, `k_attn_part`, `k_attn_combine` | nothing | 8 |
| `k_router_route` | its router row into L2 | 16 |
| `moe_ggml::k_gate_up_sh`, `k_down_sh` | the shared expert's rows into L2 | 16 |

The rule (in `pdl.cuh`): before its wait a kernel may read only what no kernel of the step
writes (weights), because with every kernel triggering its successor at once, even the kernel two
back may still be running; an L2 prefetch of anything is safe (L2 is the coherence point). Every
kernel waits before its first write and before any early return, so a kernel's completion still
implies its predecessors'. ggml's own products were already dependents (sync at their start,
trigger after their main loop). `FLASHRT_PDL=0` launches plainly.

## The expert arena in 4 KiB pages (`core/expert_arena.cpp`)

The arena (17 GB for Qwen4, 38 GB for Flash-Next) was allocated with `MADV_HUGEPAGE`. <host>'s
THP defrag setting is `madvise`, so faulting it in compacts memory synchronously: the same cause
as sw138's table load. Flash-Next's start, from a settled host, took the host's pressure (full
avg10) to 48-49% and user-1000.slice's to 50-51% within 17 s; the watchdog (limit 45) stopped
it twice (windows b and c). The live server does the same at every restart (its trace after a
restart: 15% and falling 14 s after the arena was ready).

With 4 KiB pages (window d, `d/psi.log`): **peak pressure 0.0%** on host and slice across three
Flash-Next starts, registration 1.6 s (Qwen4: 0.8 s), decode not slower (Flash-Next 122-126 tok/s
PDL off, sw137 120.4 on THP; Qwen4 197.6 / 193.0, as on THP). The engine and the tools now ask
for 4 KiB pages; `FLASHRT_ARENA_PAGES=thp` restores huge pages.

The deployed live server is the older build: until it is updated, its restarts still make the
~50% spike.

## Checks (`checks.sh`, `checks.out`, `g/`: the build as committed, 4 KiB arena by default)

- ctest with the GPU tests (`FLASHRT_TEST_MODEL` = Flash-Next's GGUF): 22 of 22 pass.
- `engine_smoke.py` plain, MTP (spec 2) and `--reuse --n 9000`: all pass.
- `server_smoke.py` against flashrt-server under `MemoryMax=56G`: all checks pass; its engine:
  "experts read into the host arena and registered in 3.4 s", "PLE table in RAM (10.73 GiB, 1.6 s)".
- Memory pressure through the whole window: peak 0.5% (host and user slice; ctest's Flash-Next
  loads included), 0.0% for the smokes and the server.

## Windows

| window | script | what |
|---|---|---|
| a | `sw139.sh`, `sw139.out` | the A/B tables above (Qwen4), KLD (Qwen4); stopped by the watchdog (limit 30) at Flash-Next's KLD |
| b, c | `sw139b.sh`, `sw139b.out`, `sw139c.out` | Flash-Next again (watchdog 45): stopped twice at ~50% (THP arena) |
| d | `arena4k.sh`, `arena4k.out`, `d/` | Flash-Next with the 4 KiB arena: pressure, KLD, PDL A/B (one order) |
| e | `mask.sh`, `mask.out`, `e/` | per-family masks (one order); Qwen4 on the 4 KiB arena |
| f | `fnswap.sh`, `fnswap.out`, `f/` | Flash-Next PDL A/B in both orders |
| g | `checks.sh`, `checks.out`, `g/` | the checks above |
