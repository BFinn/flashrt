# sw136: Qwen4-35B-A3B at depth, prefill, the server (2026-12-05)

Same model and box as sw134/sw135 (UD-IQ4_XS; RTX 5080 16 GB). Every window used lib.sh's `take_gpu`
(the live server stopped and restarted). Five scripts ran in order; each README section names its
script and log.

The first two runs failed on two engine bugs (below). The numbers that count are **sw136e**, on the
build as committed. sw136c and sw136d are the same protocol on intermediate builds.

## Cold prefill and llama.cpp (`sw136.sh`, `sw136.out`, `fr-cold-*.log`, `llama-pp-*.md`)

`fr_bench --ids wiki.ids.txt --n-prompt N --prefill-chunk auto --gen 128 --kv q8`: the whole prompt
from nothing, then 128 tokens of decode at that depth. These runs do not use the session code the
fixes below changed (fr_bench has its own prefill loop).

| Prompt | flashrt prefill | chunks | decode after it |
|---:|---:|---:|---:|
| 2,048 | 4,282 tok/s | 2,048 | 164.0 tok/s |
| 8,192 | 7,330 tok/s | 8,192 | 161.4 tok/s |
| 32,768 | 7,568 tok/s | 16,384 | 162.5 tok/s |
| 131,072 | 7,256 tok/s (18.1 s) | 16,384 | 153.1 tok/s |
| 245,760 | 6,909 tok/s (35.6 s) | 16,384 | 145.6 tok/s |

llama.cpp 8b8de44c, `llama-bench -ngl 99 --n-cpu-moe 10 -fa 1 -t 12 -n 0 -r 3` (sw134's best fit):
pp2048 1,794.5 ± 4.6 and pp8192 1,859.5 ± 11.1 tok/s at `-ub 512`. At `-ub 2048` the context does
not fit (compute buffer: cudaMalloc of 2,078 MiB failed). flashrt is 2.4x at 2K and 3.9x at 8K.

## The bugs the depth runs found

1. **Short prefills ran the reference MoE path** (`sw136.out`; `server.log`; the `P*/G*.log`).
   That path runs experts on the CPU and is Q2_0-only. A prompt adding fewer than `chunk_min` (256)
   tokens, and the tail batch after a chunked prefill, still took it. So the server's first chat
   request failed (HTTP 500), and every window-9 run died at its second depth. Fix: for experts
   other than Q2_0, short batches run on the fast path (cache hits, misses read over PCIe) in steps
   of up to 8 rows. The fast MoE host takes 8 rows (`Forward::fast_rows`).
2. **The tail ran while the expert cache was lent out** (`sw136b.out`; `rep-eng.log`,
   `rep-eng5.log`; `repro3.py`). During a chunked prefill the cache's VRAM is freed for the chunks.
   The fast-path tail then followed a device table that still pointed at the freed slots: an illegal
   address. It shows on any prompt that diverges from the previous one a few tokens before its end:
   window 9's 32K prompt shares only its first 1,036 tokens with the 1K one. Prefixes of the 32K
   prompt pass, and so do fr_bench and the plain engine smoke. Fix: the cache comes back before the
   tail runs, and `moe_block_fast` throws if the cache is released.
3. **A chunk step of 9-64 tokens fell between the paths** (`engine-smoke-reuse-d.txt` passes after
   the fix). A fixed `--prefill-chunk` can leave a last step that is too long for the fast path (8)
   and too short for chunk mode (above 64). Fix: for non-Q2_0 experts, every chunk step of a
   chunked prefill runs as a chunk however short (`Forward::set_force_chunk`); the tail does not.
4. **The server put Qwen4's reasoning in the content** (`smoke-c.txt`: 2 checks failed;
   `smoke-d.txt`: all pass). Qwen4's template ends its generation prompt with `<think>`, with no
   newline after it, and the server only looked for `<think>\n`. Fix: `opens_reasoning()`, with a
   unit test. Its `effort` variable already maps `enable_thinking: false` to `off`.

sw136d ran the tail as one more chunk instead of fast-path batches. That kept a prompt's state
independent of where its tail checkpoint falls, but it streams every layer's experts again for a
few tokens: the 32K prompt took 4.86 s against 4.63 s (`sw136d-summary.txt`). sw136e is back on the
fast-path tail.

## Checks (`sw136e.out`)

- ctest on the committed tree, GPU tests included (`FLASHRT_TEST_MODEL` = Flash-Next's GGUF, as
  sw134): 21 of 21 pass, none skipped (run in its own window, terminal output only).
- Server unit tests: 54 pass (`server-test-d.log`; the server code did not change after sw136d).
- `engine_smoke.py`: plain, with the MTP head, and `--reuse --n 9000` (prefix reuse through the host
  checkpoints: tail, middle, cancelled): all pass.
- `server_smoke.py` against flashrt-server with the head and a 64K context: all checks pass,
  including reasoning in a stream and Anthropic thinking blocks.
- `repro3.py` (sw136b's crash: the 1K prompt, then 2K and 32K that diverge from it): both done.
- `engine_smoke.py --faults` (`--ctx 8192 --prefill-chunk 512`): the faults are reported and the
  engine keeps serving. The state check fails its tolerance, see below.

## The fault check's tolerance, and chunk boundaries

`--faults` re-runs its reference prompt cold after each fault and asks for KL ≤ 0.001 at the first
generated position. On Flash-Next the reference and the re-run took the same path. Here the re-run
splits off a tail (bug 2's checkpoint), so its prompt runs through different steps from the
reference's. At this position the top two logits are nearly tied (18.10 against 17.99), and two
routes through the same state differ visibly.

- **Fast-path batches against the chunk path** (`fastbatch.py`, `fastbatch.out`; extensions of a
  2,048-token prompt by 1-248 tokens): KL 0.02-0.07 at the next position. Running even the last
  token alone through the decode path gives 0.072.
- **Chunk size alone** (`chunksens.py`, `chunksens.out`; one cold 2,048-token prompt in fresh
  engines): KL against one chunk of 2,048 is 0.010 (1,024), 0.022 (512), 0.051 (1,000) and 0.205
  (777). Flash-Next on the same build and ids stays at or below 0.00006, but its top token there is
  certain (22.9 against 15.1), so that position says little.
- **Over 8,190 positions** (`fr_kld --ctx 8192 --chunks 2 --kv q8`, prefill-path logits against
  sw134's llama.cpp base; `fr-kld-prefill-c*.log`):

| `--prefill-chunk` | KLD mean | median | p99 | p99.9 | max | same top |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 (no boundary) | 0.016841 | 0.005438 | 0.183 | 0.460 | 1.50 | 94.86% |
| 512 | 0.017241 | 0.005310 | 0.195 | 0.559 | 2.59 | 95.01% |
| 1,000 | 0.018042 | 0.005380 | 0.186 | 0.671 | 2.28 | 95.02% |
| 777 | 0.018458 | 0.005497 | 0.195 | 0.723 | 2.14 | 95.01% |

Chunk boundaries cost a little: the median holds, the tail grows, and boundaries that are not a
multiple of 4 cost most. 777 and 1,000 land just above llama.cpp's own spread on this model
(0.0147-0.0177). The engine picks chunks of 2K-16K, so real prompts have few boundaries. **Open
item:** find which block carries state across a boundary less exactly. Suspects: the indexer's
pooling of a partial 4-token block, the PLE n-gram history, the GDN conv state.

## Window 9 (`sw136e-w9.out`, `sw136e-summary.txt`)

Window 9's protocol as sw128: `bench/reference/w9-ids.json` (Qwen4's token list, merges and
pre-tokenizer regex equal Flash-Next's, sw134, so these are its ids), one growing conversation,
384 tokens per depth without stopping at end-of-sequence, greedy. P: no head. G: MTP head, 2 drafts
per round (Q8_0 head experts, the draft vocab). 3 runs per arm, interleaved, fresh engine per run.
The engine runs at its defaults (q8 host KV with a hot set of 4,096 blocks).

| Decode tok/s | 1K | 32K | 134K | 250K |
|---|---:|---:|---:|---:|
| P, no head | 150.1 ± 1.4 | 148.2 ± 0.1 | 141.9 ± 0.2 | **137.0 ± 0.1** |
| G, head, spec 2 | **299.7 ± 0.4** | 190.0 ± 0.0 | 157.6 ± 0.2 | 142.3 ± 0.1 |
| G's draft acceptance | 88.5% | 56.7% | 46.2% | 44.1% |
| Flash-Next, sw128 (P / G) | 103.5 / 127.9 | 95.5 / 111.3 | 93.9 / 103.7 | 91.9 / 104.9 |

| Prefill of the new tokens, P | 32K (cold) | 134K (+101K) | 250K (+117K) |
|---|---:|---:|---:|
| tok/s | 7,082 | 7,187 | 6,609 |
| seconds | 4.63 | 14.09 | 17.66 |
| Flash-Next, sw128 (tok/s) | 5,635 | 5,683 | 5,254 |

- **Against Flash-Next on this box** (sw128, same protocol): P is 45-55% faster at every depth, G
  2.3x at 1K and 36% at 250K, and prefill 26% faster.
- **The head pays less with depth:** acceptance falls from 88% to 44%, and at 250K the head adds 4%.
  The rates depend on the text the model writes. sw136d's greedy text differed (its tail took
  another route), and its G arm ran at 216 tok/s at 32K and 237 at 134K, with acceptance 70% and
  92% (`sw136d-summary.txt`). P moved by at most 3% between the two builds.
- **Expert cache:** 7,615-7,638 slots without the head (74.4-74.6% of the experts), 6,902-6,942 with it.
  The decode hit rate is 98.1-99.7%.
- VRAM peak 15,340 MiB (P) and 15,364 MiB (G). SM clock 2,790-2,820 MHz, 51-55 C.

sw136c (`sw136c-summary.txt`, the build before bug 3's fix) measured the same within 0.2% in P and
G, except the 1K P row (149.7).
