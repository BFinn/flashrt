# sw147: MTP verify windows (the fused GDN kernel, attention occupancy), and where Flash-Next's rounds go (2026-12-07)

The live server runs Flash-Next with MTP spec 2, so most of its decode is 3-token verify windows.
This pass profiles those rounds and makes the window path faster. Same box and inputs as
sw134-sw145.

**Result: Qwen4 MTP spec 2 +1.8% and plain decode +2.1%. These are all of sw142-sw147's
switchable changes together, against none, in one process (`f/`). Flash-Next is neutral (±0.1%).
Everything bit-exact.** Flash-Next's rounds are bound by CPU expert misses, which these kernels do
not touch.

## Where a Flash-Next MTP round goes (`w1.sh`, `logs/w1.out`, `prof-fnmtp-summary.txt`)

Per round (1.95 tokens): draft 0.81 ms, verify 12.4 ms, commit 0.37 ms. The host computes missed
experts for 1.93 ms per token (~3.8 ms a round; 36.9% of the experts fit the VRAM cache; hit rate
~93%). On the GPU timeline `k_moe_combine_db` waits 62 us per call for them, 19% of the step. At
~1.3 MB per Q2_0 expert this is close to what host memory bandwidth allows, so only a higher hit
rate would move it much. Next come the hc mix (~22 us a mix at T = 3) and attention (42 us a call:
`k_attn_part<12>` used 203 registers, one block per SM, so 198 blocks ran in three waves).

- **PCIe zero-copy misses again** (`--pcie-frac` 0 / 0.35 / 0.5, `logs/pcie-*.log`): verify
  12.38 / 12.12 / 12.57 ms a round. Not separable from text: a miss computed on the GPU rounds
  differently than on the CPU, so the arms generate different text, with different misses (27.1K
  against 23.0K) and acceptance. As sw15: no clear gain; left off.

## Kept

1. **`k_gdn_fused` for verify windows** (T 2-4; `gdn.cu`). The conv over each channel's
   sliding window, the norms, alpha / beta and the delta rule per token. It also writes what
   `gdn_rewind` reads: the window's conv outputs (q / k by the key group's first block, v by
   their owner), g and beta, and the state before the window (`S_bak`). Window 2 (`logs/w2.out`):
   Qwen4 MTP **+1.23%** (258.3 against 255.2, positions balanced), plain +1.31%, Flash-Next MTP
   −0.2%. The same rounds, acceptance and tokens with and without, on both models. KLD 0.016944 on
   the decode path and verify windows.
2. **`k_attn_part` in two halves for windows** (`qsa.cu`, `HALF`). The K rows and V values load in
   two halves of the 64-cell split, every sum in its order, under `__launch_bounds__(256, 2)`:
   Qwen4's group of 8 at 128 registers (was 166-184), two blocks an SM. Window 3: Qwen4 MTP
   **+0.44%**, same rounds and tokens, verify-window KLD 0.016944. Flash-Next's group of 12 would
   spill 864 bytes this way, so:
3. **Flash-Next's 12 heads as 2 blocks of 6, in halves, for windows** (`NSUB`). 121-125
   registers, no spills. Window 4: MTP **+0.3%** in both runs, plain −0.2% (hence windows only).
   Same rounds and tokens; decode KLD 0.008510; verify-window KLD 0.008692 with and without (`f/`).

Switches: `FLASHRT_GDN_FUSED`, `FLASHRT_ATTN_HALF`, `FLASHRT_ATTN_SPLIT12` (=0 off).

## Together (window 5, `w5.sh`, `logs/w5.out`, `logs/f/`: the build as committed)

Every `exp_arm` path on against all off in one process (sw142's q, k, v launch; sw143/145/147's
fused GDN; this attention), both orders averaged:

| | on | off | |
|---|---:|---:|---:|
| Qwen4 2K plain (8 windows x 2) | 203.70 | 199.45 | **+2.13%** |
| Qwen4 MTP spec 2 (6 x 2) | 260.36 | 255.86 | **+1.76%** |
| Flash-Next plain | 124.18 | 124.20 | 0.0% |
| Flash-Next MTP spec 2 (the live server's mode) | 143.89 | 143.75 | +0.1% |

Checks (`checks.sh`, `logs/checks.out`, `logs/g/`): ctest with the GPU tests 22 of 22; engine smoke
plain, MTP and `--reuse` pass; server smoke under `MemoryMax=56G` passes; peak memory pressure 0.0%.
