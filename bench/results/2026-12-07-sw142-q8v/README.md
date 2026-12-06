# sw142: the QSA layer's q, k and v in one Q8_0 launch at decode (2026-12-07)

sw140's list: the QSA layer's three input products (q 8,192 rows, k and v 512 each, all Q8_0, the
same input) ran as three MMVQ launches. A new kernel (`kernels/cuda/mmvq_q8_0.cu`) runs them in one
grid. It sums each row as ggml's MMVQ does at one token (4 warps per row; thread t takes blocks
t / 4 + 32 i; warps 1-3 into warp 0 in order, then a butterfly), so the results are the same bit
for bit. As a dependent launch it loads its weights into registers before it waits. Same model,
box and inputs as sw134-sw140.

**Result: +0.76% at 2K (200.74 against 199.23 tok/s), +0.69% at 32K, Flash-Next +0.3%;
bit-exact.** The same kernel for single Q8_0 products (ssm_out, attn_output) was no faster than
MMVQ, so `gemv::matvec_q` keeps MMVQ there.

## Results (window f: `w6.sh`, `logs/w6.out`, `logs/f/`, the build as committed)

In one process, windows alternating (`fr_bench --exp-ab`; `FLASHRT_Q8V_QKV=0` turns it off), both
orders:

| | one launch | three | |
|---|---:|---:|---:|
| Qwen4 2K, 3 runs x 8 windows x 2 orders | 200.74 | 199.23 | **+0.76%** |
| Qwen4 32K, 4 windows x 2 orders | 194.44 | 193.11 | +0.69% |
| Qwen4 MTP spec 2, by window position | | | +0.0% (verify windows are 3 tokens; one-token path only) |
| Flash-Next 2K, by window position | | | +0.3% |

- **Exact:** the same tokens with and without (`f/tok*.log`, Flash-Next `f/fn-tok*.log`). KLD
  0.016944 on the decode path and on verify windows, 0.008510 for Flash-Next: sw137-sw140's to the
  last digit.
- **Checks** (`checks.sh`, `logs/checks.out`, `logs/g/`): ctest with the GPU tests 22 of 22; engine
  smoke plain, MTP and `--reuse` pass; server smoke under `MemoryMax=56G` passes; peak memory
  pressure 0.0%.

## The way there (windows 1-5, `logs/w1.out`..`w5.out`)

- **First version: −4.7%** for both parts (−5.5% with every one-token Q8_0 product on the new
  kernel; −3.3% for q, k, v alone), though bit-exact (window 1: same tokens, KLD 0.016944). Not the
  early trigger (window 2: no change without it). Not the dependent launch either (window 3,
  launched plainly: −7.3%). **The cause:** the kernel picked its matrix by indexing its parameter
  arrays (`a.w[m]`) with a runtime index, so the compiler copied the parameter struct to local
  memory in every thread. Picking it with selects (window 4): one-token Q8_0 products alone −0.3%,
  q, k, v in one launch +0.8%.
- **The early trigger** (`pdl_trigger` at the kernel's start, as the single-wave kernels do), tried
  again with the fixed kernel (window 5): −1.4% for the single products, −0.3% for q, k, v. These
  grids run in several waves, and a dependent that starts at once (the hc down kernel holds its
  weights in registers while it waits) takes the slots their later waves need. MMVQ never triggers
  early either.
- A ptxas scan of the decode kernels for the same problem (stack frames, spills) found none in the
  hot kernels; `k_hc_up_mix2<1, Q6_K>` spills 8 bytes under its 64-register cap, which keeps it in
  one wave.

The flags of windows 1-5 (`FLASHRT_Q8V`, `FLASHRT_Q8V_TRIGGER`) went with the dropped code.
