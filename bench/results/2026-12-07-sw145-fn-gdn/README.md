# sw145: k_gdn_fused for Flash-Next (2026-12-07)

The owner's next item: sw143's fused GDN kernel for Flash-Next, the live server's model. Its GDN
layers differ from Qwen4's: separate qkv and gate tensors of mixed types (no sw140 merge), BF16
alpha / beta (computed with their gates by `linear_multi`'s `k_bf16_multi`), a 2,560-wide input, and
48 value heads over 16 key groups. Its decode step (`prof.sh`, `prof-fn-summary.txt`,
`prof-fn-token.txt`): qkv product 17 us, gate product 11 us, `k_bf16_multi` 2.8 us, `k_gdn_conv`
3.2 us, `k_gdn_delta_norm` 7.8 us, ssm_out 13.8 us.

`k_gdn_fused<128, false>` takes alpha and beta from `k_bf16_multi`, read after its wait, and does
the rest as for Qwen4: conv of the block's channels, state and history loaded before the wait,
delta rule, gated norm. The q / k history is now shared by 3 heads x 4 blocks, and the last of the
12 writes it. One token, outside windows; `FLASHRT_GDN_FUSED=0` turns it off.

**Result: exact, and neutral for speed.** Same tokens with and without (`logs/fn-tok*.log`;
Qwen4's `logs/q-tok*.log` too), KLD 0.008510 (`logs/fn-kld.log`). In one process, windows alternating,
the two orders averaged so each arm has every window position (Flash-Next's adaptive cache warms
over a run):

| | fused | conv + delta | |
|---|---:|---:|---:|
| Flash-Next 2K, run 1 (6 windows x 2 orders) | 123.87 | 123.77 | +0.1% |
| Flash-Next 2K, run 2 | 122.63 | 122.23 | +0.3% |
| Flash-Next MTP spec 2 (the live server's mode) | 143.32 | 143.45 | −0.1% |

The separate conv kernel cost only 3.2 us a layer here, and part of that work now sits in the
delta kernel. The live server decodes in MTP's 3-token verify windows, which keep the two
kernels.

Checks (`checks.sh`, `logs/checks.out`, `logs/g/`): ctest with the GPU tests 22 of 22; engine smoke
plain, MTP and `--reuse` pass; server smoke under `MemoryMax=56G` passes; peak memory pressure 0.2%.

What the profile says matters for Flash-Next (per token at 2K, nsys):

- **The PLE table is on the SSD.** It is 26.8 GiB and does not fit beside the 38 GB expert arena,
  so the step waits for its rows: an 824 us gap per traced token.
- **CPU expert misses:** `k_moe_combine_db` waits for the CPU's missed experts, 18.2 us x 48 a
  token (~0.87 ms).
- **`k_route`**, one block, 7.6 us x 48.
