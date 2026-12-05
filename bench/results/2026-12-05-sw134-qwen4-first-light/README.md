# sw134: Qwen4-35B-A3B first light (2026-12-05)

**Model:** `unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ4_XS (both shards; sha256 checked against the
repository's LFS ids). Its experts are IQ4_XS gate/up and Q4_K down: 16,640 MiB for 10,240
experts, against the RTX 5080's 16,303 MiB. The n-gram table is the second shard (10,987 MiB,
IQ4_NL). **Box:** the 16 GB box (RTX 5080, 7900X, 64 GB DDR5-3600).

**Engines:** flashrt branch `qwen4-35b` (`sw134.sh` at da1227d; the flashrt rows at 713faed,
`sw134b.sh`); llama.cpp 8b8de44c (master on 2026-12-04, with `model: qwen4` #33626).

## Scripts

- `sw134.sh`: GPU ctest, fr_inspect, llama.cpp's KLD base and llama-bench rows, then flashrt. Its
  flashrt steps stopped at load (`GpuWeights: no tensor blk.0.hc_attn_down.weight`): this GGUF
  fuses hc down and inject. Fixed in 713faed together with the prefill's expert planes.
- `sw134b.sh`: the flashrt rows and the noise floor, rerun at 713faed.
- `sw134.out`: sw134.sh's console.

## Results

**Decode and prefill at 2K** (llama-bench `-p 2048 -n 128 -r 3`; flashrt `fr_bench --n-prompt 2048
--gen 128 --windows 3 --kv q8`, greedy, no MTP):

| Engine | Decode tok/s | Prefill tok/s (2,048) | Evidence |
|---|---:|---:|---|
| llama.cpp, experts of 10 layers on the CPU (`-ncmoe 10`, the fewest that fit) | 110.02 ± 0.19 | 1,854.5 ± 5.9 | `bench-ncmoe10.md` |
| llama.cpp, `-ncmoe 12` | 104.01 ± 0.87 | 1,730.6 ± 9.6 | `bench-ncmoe12.md` |
| llama.cpp, every expert on the CPU | 53.68 ± 0.09 | 865.3 ± 12.3 | `bench-cpu-experts.md` |
| **flashrt**, 3 windows of 128 | 143.96 / 144.60 / 144.49 | 4,240.8 | `fr-decode-2k.log` |

- `-ncmoe 8` does not fit (out of memory creating the context, `bench-ncmoe8.err`).
- flashrt's expert cache: 8,037 slots (78.5% of the experts) after the prefill; hit rate 99.86%
  over the 384 tokens, the 172 misses read over PCIe (none on the CPU: there is no CPU kernel for
  these types).
- One window of 128 tokens at one depth: no depth curve yet, and llama-bench's tg128 runs from an
  empty context, flashrt's at 2K. Read the rows as a first comparison, not a result.

**KLD** against llama.cpp's FP16-KV base of the same GGUF (2 x 8K wikitext-2 test, ubatch 512,
experts on the CPU; `kl8k-base.log`, PPL 5.2491):

| Run | KLD mean | Same top | PPL ratio | Evidence |
|---|---:|---:|---:|---|
| llama.cpp, q8_0 KV (ubatch 512) | 0.014653 | 95.51% | 1.00062 | `kl8k-llama-q8.log` |
| llama.cpp, ubatch 16 (f16 KV) | 0.017678 | 94.95% | 1.00404 | `kl8k-llama-ub16.log` |
| flashrt, decode path (`--fast`), q8 KV | 0.015408 | 95.02% | 1.00242 | `fr-kld-fast.log` |
| flashrt, prefill path (chunks of 8,192), q8 KV | 0.016841 | 94.86% | 0.99973 | `fr-kld-prefill.log` |
| flashrt, prefill path, f16 KV | 0.017204 | 95.08% | 1.00180 | `fr-kld-prefill-f16.log` |

- flashrt is within llama.cpp's own spread on this model: a ubatch change alone moves llama.cpp
  by 0.0177. The band is about twice Flash-Next's (0.008-0.009 there): this model is more
  sensitive to the order and rounding of the sums, so its gate is set from these rows.
- In the decode-path run the cache had 5,105 slots (49.9%): fr_kld holds the chunk buffers. Its
  hit rate was 97.26%.

**ctest** (`ctest.log`): 21/21 with the GPU free, `FLASHRT_TEST_MODEL` = Flash-Next's GGUF (the Q2_0
paths unchanged by the branch).

**fr_inspect** (`inspect.log`): 40 layers (10 QSA, 30 GDN), d_model 2048, 256 experts top-8, hc
rank 256; dense VRAM 2,349 MiB; the trunk's NextN layer skipped (30 tensors, 566 MiB).

## What is not done yet

- The hc mix runs its generic path (the fused decode kernels read BF16 or Q8P; these hc weights
  are Q8_0 and Q6_K).
- No MTP head, no depth runs, no server run.
