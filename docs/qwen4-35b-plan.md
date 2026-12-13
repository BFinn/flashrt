# Plan: Qwen4-35B-A3B on cooper (RTX 5080 16 GB), as fast as possible

Status: **accepted 2026-12-05, Phase 0 in progress.** Every number marked *(est.)* is
arithmetic from `config.json` and file sizes, not a measurement.

Decisions (owner, 2026-12-05):
1. Extend flashrt, on branch `qwen4-35b`.
2. Weights download to cooper.
3. **UD-IQ4_XS first.** Its experts (~17 GB *est.*) do not all fit in 16 GB, so the first
   working configuration is 4-bit experts with the rest in host RAM (S2 below), and the
   lower-bit, all-resident designs (S1/S3) are measured against it rather than replacing it
   up front.
4. Version control synced first (done: laptop and cooper both at `f3a7b80` on `main`).

Progress:
- **2026-12-05, sw134** (`bench/results/2026-12-05-sw134-qwen4-first-light`): Phase 1's gate is met
  for UD-IQ4_XS. flashrt loads the GGUF (NextN in the trunk skipped; fused attn_qkv_gate,
  ssm_beta_alpha and hc down_inject split into views; Q5_K embedding gather), runs the IQ4_XS/Q4_K
  experts in ggml layout (decode: `kernels/cuda/moe_ggml`, every miss over PCIe; prefill: grouped
  MMQ on gate/up/down planes). At 2K: decode 144.0-144.6 tok/s, prefill 4,241 tok/s, against
  llama.cpp's 110.0 and 1,855 (`-ncmoe 10`). Cache 78.5% of experts, hit rate 99.86%. KLD 0.0154
  (decode) / 0.0168 (prefill), inside llama.cpp's own spread on this model (0.0147-0.0177); the
  gate for this model is set from those rows.
- **2026-12-05, sw135** (`bench/results/2026-12-05-sw135-qwen4-decode`): the MTP head works unchanged
  (separate Q8_0 GGUF, Flash-Next's draft-vocab ranking: identical token lists); spec 2 with Q8_0
  head experts is best (now the default next to a non-Q2_0 target). The fused hc decode kernels read
  the GGUF's Q8_0/Q6_K hc weights in place (exact; converting them at load was faster but failed the
  band). At 2K: plain 152.6-153.4 tok/s (KLD 0.016944), MTP spec 2 194-216 tok/s; verify windows
  exact. The server renders Qwen4's template ({% generation %} tags) and accepts its pre-tokenizer.
- **2026-12-05, sw136** (`bench/results/2026-12-05-sw136-qwen4-depth`): window 9 end to end. Decode
  without / with the head: 1K 150 / 300, 32K 148 / 190, 134K 142 / 158, 250K 137 / 142 tok/s
  (Flash-Next sw128: 92 / 105 at 250K). Prefill of a turn's new tokens 6,600-7,200 tok/s; a cold
  245K prompt in 35.6 s; llama.cpp prefill 1,795-1,859 tok/s. Fixed on the way: short prefills and
  a prompt's tail took the Q2_0-only reference path; the tail ran while the expert cache was lent to
  the chunks (illegal address); a 9-64 token chunk step; the server's reasoning split after a bare
  `<think>`. server_smoke, engine_smoke (plain, head, reuse) pass. Open: chunk boundaries cost a
  little KLD (0.0168 in one chunk, 0.0172-0.0185 in chunks of 512-1,000), and engine_smoke --faults'
  0.001 tolerance does not hold for a re-run whose prompt takes another route.
- **2026-12-06, sw137** (`bench/results/2026-12-06-sw137-qwen4-fusion`): kernel fusion, every change
  bit-exact (KLD 0.016944 decode and verify windows, 0.016841 prefill; Flash-Next 0.008510, +2.2%).
  Decode at 2K 152.8 -> 182.5 tok/s, at 32K 162.4 -> 183.8, MTP spec 2 206.8 -> 216.1; 1,286 -> 697
  kernels per token. The hc mix's fast path at rank 256 with the combine folded in (decode too); router,
  shared gate and routing in one launch, routing records kept on the GPU; the shared expert inside the
  routed launches (MMVQ's summation order); GDN conv + alpha/beta + gates, and delta + norm + Q8_1;
  the hc output's Q8_1; attention loads and a one-CTA index selection at short context. A persistent
  single-kernel hc (grid barrier) lost 6% and was dropped.
- **2026-12-06, sw138** (`bench/results/2026-12-06-sw138-ple-ram`): the PLE table (10.73 GiB) in RAM
  when it fits (loaded in 1.5 s after start, 4 KiB pages: with MADV_HUGEPAGE the load held memory
  pressure at 50-60%), decode +2.0% in one process, prefill at 32K 7,525 -> 8,046 (one run), bit-exact
  (KLD 0.016944). `core/mem_guard`: under pressure the table goes back to the SSD; when memory runs out
  (available < 1.5 GiB, or PSI full >= 40% for 3 s, cgroup limits and pressure included) the kill
  switch stops inference and the engine exits with 75, which the server and the unit
  (`RestartPreventExitStatus=75`) pass on.
- **2026-12-06, sw139** (`bench/results/2026-12-06-sw139-pdl`): the decode chain as programmatic
  dependent launches (hc down, GDN, router, MoE, combine, attention; weights or L2 prefetches before
  the wait), bit-exact: decode at 2K +3.2% (197.5 against 191.4 in one process), 32K +2.5%, MTP +0.6%,
  Flash-Next +1.6%. The expert arena in 4 KiB pages: Flash-Next's start no longer takes memory
  pressure to ~50% (0.0%), decode no slower.
- **2026-12-07, sw140** (`bench/results/2026-12-07-sw140-prof`): the profile after sw139. No kernel is
  instruction-bound (the experts' products issue ~0.6M warp-instructions a token, under 1 us), so no
  assembly: the loss is the latency-bound chain (~525 GB/s average against ~900). fr_bench's MTP
  drafter used the full LM head (`set_vocab` cleared its own ids; the engine was not affected):
  fixed, fr_bench MTP spec 2 +10.8% (231.4 -> 256.4). The GDN decode's qkv and gate as one product of
  the fused tensor, bit-exact: +0.9% (199.5 against 197.6). Dropped, all slower: L2 prefetch of the hc
  weights ahead (-2.0%), several rows per warp in the MoE kernels (-0.7 to -2.4%). Verify windows run
  the same kernels as plain steps; their extra cost is the MoE bytes of ~18-20 distinct experts.
- **2026-12-07, sw141** (`bench/results/2026-12-07-sw141-deploy`): the live server on 78b9063; its
  restart's peak memory pressure 0.0% (was ~50%), the unit with `RestartPreventExitStatus=75`.
- **2026-12-07, sw142** (`bench/results/2026-12-07-sw142-q8v`): the QSA layer's q, k, v in one Q8_0
  launch at decode (MMVQ's sums bit for bit, weights loaded before the dependent wait): +0.76% at 2K,
  +0.69% at 32K, Flash-Next +0.3%. Lesson: a kernel that indexed its parameter arrays at run time
  ran from local memory (-4.7% until fixed); multi-wave kernels must not trigger dependents early.
- **2026-12-07, sw143** (`bench/results/2026-12-07-sw143-hc`): the hc mix is ~88% latency chain (its
  weights in L2 save 1.4 of 11.8 us a mix). The GDN conv, alpha / beta and delta rule in one launch at
  one-token decode (`k_gdn_fused`, loads of earlier steps' state before the dependent wait), bit-exact:
  +1.22% at 2K (201.8 against 199.4), +1.14% at 32K.
- **2026-12-07, sw144-sw147**: deploys of 6a35087 and 532cdcb (peak pressure 0.0% each). k_gdn_fused for
  Flash-Next (BF16 alpha / beta) and for MTP verify windows (writing what the rewind reads); attention
  for windows in halves (128 registers, two blocks an SM) and Flash-Next's 12 heads as 2 x 6. All exact.
  Together with sw142-143: Qwen4 plain +2.1%, MTP +1.8%; Flash-Next neutral. Flash-Next's MTP rounds are
  bound by CPU expert misses (~3.8 ms of a 13.6 ms round; 36.9% of experts fit VRAM).
- Next: the chunk-boundary item; Flash-Next's miss cost (hit rate: cache size, policy); the hc mix's
  latency chain.

## 1. What we are dealing with

**Model** (`Qwen/Qwen4-35B-A3B`, released 2026-12-03; GGUF `general.architecture = qwen4exp`,
the same architecture string flashrt already loads for Qwen3.8-Flash-Next):

| | Qwen4-35B-A3B | Flash-Next (what flashrt runs today) |
|---|---|---|
| Layers | 40 (30 GDN + 10 full/QSA attention, every 4th) | 48 (36 GDN + 12 QSA) |
| d_model | 2048 | larger |
| MoE | **256 experts, top-8**, expert FFN 512, 1 shared expert (512) | 512 experts, top-10 |
| Attention | 16 heads, 2 KV heads, head_dim 256, partial RoPE 0.25, sigmoid output gate | head_dim 256 |
| Indexer (sparse attention) | 4 heads x 128, 1 KV head, budget 2048, compress 4 | same scheme |
| GDN | 16 key heads / 32 value heads, dim 128, conv 4 | dim 128 |
| Hyper-connections | hc_count 4, **low rank 256** | hc 4, rank 320 |
| N-gram (PLE / "engram") table | ngram 3, 8 heads/ngram, 10.73 GiB as IQ4_NL (the GGUF's shard 2) | same mechanism |
| MTP | 1 layer, shipped as a separate `mtp-...-Q8_0.gguf` (1.87 GiB) | separate GGUF too |
| Vision | mmproj 0.84 GiB (F16), interleaved mRoPE | text only in flashrt |
| Context | 1,048,576 max positions | |

**Box** (cooper): RTX 5080 16 GB (15.92 GiB usable, 960 GB/s), Ryzen 9 7900X (AVX-512),
64 GB DDR5-3600 (33.6 GB/s), PCIe Gen5, 180 GB free disk. CUDA 12.9.

**Reference point** (the attachments; `alesha-pro/Strata@qwen4-opt` README): on a *24 GB* RTX
3090, UD-IQ4_XS with all 10,240 experts in VRAM, 256K int8 KV, MTP and CPU vision in
23,954 MiB: 181.4 tok/s plain decode, 288.8 (prose) / 319.6 (code) with MTP, prefill
2,497 (pp2048) / 3,006 (pp8192). Their ideas: a fused 256x8 router + resident planner,
MTP head repacked Q4_0 with a 40.5K-token draft vocab, vision tower on the CPU, n-gram table
in RAM. (Their harness is not ours; flashrt's README already notes that Strata's cache path
warns it is not correct, so their MTP numbers are not like-for-like.)

## 2. The core problem: 16 GB, not 24

Sizes *(est., from config)*:
- Routed experts: 3 x 2048 x 512 = 3.15M params each, x 10,240 = **32.2B params**.
  At 4.25 bpw (IQ4_XS) that is ~17.1 GB, more than the whole card. At ~3.0 bpw it is ~12.1 GB.
- Active per token: 8 x 40 experts = 1.0B routed params, plus ~1.9B non-routed (GDN and
  attention projections, shared experts, LM head 248,320 x 2048 = 0.51B).
- KV for the 10 attention layers: 10,240 values per token, ~10.9 KB at q8 -> **~2.8 GB at 256K**.
- Plain-decode traffic at ~3 bpw experts, ~5 bpw dense: ~1.6 GB per token -> a hard ceiling
  of ~600 tok/s at 960 GB/s. **About three quarters of that traffic is the dense part**
  (GDN projections + LM head), not the experts. This is the opposite of Flash-Next, where
  expert misses set the pace. Two consequences:
  1. Speculative decoding pays well here: a verify window reads the dense weights once for all
     its tokens. (On the 5080 the README of `rtx5080-llm-configs` found MTP *lost* on the 177B
     MoE because every draft token pulled new experts over PCIe; that does not apply if every
     expert is in VRAM.)
  2. Expert bit-width matters mostly for *fit*. Dense-weight formats and kernel efficiency
     matter most for *speed*.

So the target design is: **every expert resident in VRAM, nothing streamed over PCIe during
decode.** That is achievable only at ~3 bits per expert weight on average. Three ways to get
there, decided by Phase 0 measurements:

- **S1, uniform low-bit experts** (e.g. IQ3_XXS / Q3_K-class, ~12 GB). Simplest; quality cost
  measured by KLD.
- **S3, per-expert mixed precision (the preferred bet).** Routing is skewed; spend bits where
  traffic and sensitivity are. Hot experts at 4-bit, cold ones at 2-3 bit, total chosen to fit
  the budget, assignment computed offline from a routing histogram x imatrix-weighted error.
  Stock GGUF cannot express per-expert types (one type per stacked tensor), but flashrt
  already repacks experts into its own arena, so the pack format can.
- **S2, fallback:** 4-bit experts with flashrt's existing VRAM cache + host misses. Only if
  S1/S3 fail the quality gate. Costly because the miss path (CPU kernel, slot arena) is Q2_0-
  only today.

KV: flashrt's **host KV + GPU hot set** (built for Flash-Next at 245K) removes most of the
2.8 GB from VRAM; QSA reads only ~2K cells per layer per token. That is what makes 256K
possible next to resident experts on 16 GB.

## 3. Where the code goes

**Extend flashrt (new branch `qwen4-35b`), not a new engine.** The GGUF architecture is the same
`qwen4exp`; the GDN, QSA, hyper-connection, PLE, MTP, speculation, prefill, server and bench
code all apply. What blocks it today is the table in `docs/interfaces.md`:

| Assumption today | Qwen4-35B-A3B | Work |
|---|---|---|
| Experts are Q2_0 only (arena, slots, CPU kernel, GPU hit kernels) | needs ~3-4 bit formats | expert quant-pack interface; GPU grouped GEMV/GEMM for 1-2 new formats |
| `d_model % 512 == 0`, top-k <= 16, experts <= 1024 | 2048, 8, 256 | fine; specialize the route kernel for 256x8 |
| hc fused up-mix v2 needs rank 320 | rank 256 | generalize `hc.cu` |
| head_dim 256, GQA group <= 16 | 256, group 8 | fine |
| GDN key dim 128, conv <= 8 | 128, 4 | fine |
| Cache/miss bookkeeping in every decode step | not needed when all experts are resident | a "resident" MoE path: identity slot table, no miss records, no host traffic |

Clean-room rule (until 2026-12-13): Strata's *ideas* (above) were used; its `src/` was not opened. The rule was dropped on 2026-12-13 (Strata is MIT; `docs/clean-room.md`).
llama.cpp (MIT, `model: qwen4` #33626, merged 2026-12-04) may be vendored/consulted as before.

## 4. Phases and gates

### Phase 0: setup, baselines, measurements (decides S1/S2/S3)
1. **Reconcile flashrt.** The laptop's `main` has an unpushed commit (`be80c27` evalplus);
   cooper sits on branch `bfcl-eval` with an unpushed `df1f79a` and an untracked
   `sw133-bfcl` folder. Push/merge both, branch `qwen4-35b` from the result.
2. **Downloads on cooper** (~90 GB of 180 GB free): `UD-IQ4_XS` (30 GB), `Q8_0` (56 GB, the
   quality reference and the requantization source), `MTP/mtp-...-Q8_0.gguf`, `mmproj-F16`.
   BF16 (105 GB) only if Q8_0 turns out not to be good enough as a source.
3. **Baselines on cooper** (flashrt-server stopped for the window via `bench/lib.sh`):
   - llama.cpp upstream at #33626+: UD-IQ2_M fully on GPU; UD-IQ3_XXS/Q3_K_XL with the fewest
     experts on CPU (`--n-cpu-moe`); UD-IQ4_XS with experts offloaded. With and without MTP.
   - Strata `qwen4-opt` built for sm_120 as the reference engine (binary only), with its expert
     cache since IQ4_XS does not fit 16 GB.
   - Protocol: flashrt's window 9 (1K / 32K / 134K / 250K) plus a prose and a code prompt
     like the reference post, so the numbers can be read next to it.
4. **Measurements that decide the design:**
   - exact byte budget from the tensor directory (dense vs experts vs LM head vs PLE);
   - routing histogram per layer over wikitext + code + an agent trace (`tools/moe-skew.cpp`
     from rtx5080-llm-configs): how much routing mass the top N% of experts carry;
   - **KLD vs the Q8_0 reference** (FP16 KV, 2 x 8K wikitext + a code set) for UD-IQ2_M,
     IQ3_XXS, IQ3_S, Q3_K_XL, IQ4_XS: the quality-vs-size curve that S1/S3 must beat.
   - **Gate:** pick S1/S3/S2 and the expert-bit budget in writing (`bench/results/...-sw2xx`).

### Phase 1: load and run correctly (no speed work)
- Parse 256x8 / d 2048 / hc rank 256; load the split GGUF (trunk, engram shard, separate MTP).
- Expert quant-pack interface; first format = IQ4_XS-in-VRAM via the stock path with a short
  context, so correctness can be checked before the fit problem is solved.
- Resident MoE path (no cache/miss machinery).
- **Gate:** KLD vs llama.cpp's same-quant reference within flashrt's usual band; ctest,
  engine_smoke, server_smoke green.

### Phase 2: fit everything in 16 GB (S3)
- Offline tool: Q8_0 -> per-expert format assignment under a VRAM budget, from the routing
  histogram x imatrix error; writes a flashrt expert pack.
- GPU kernels for the chosen low-bit format(s) (grouped by format inside a layer's launch).
- Sweep the budget; **gate:** KLD at or below the best stock quant that fits, with a stated
  target close to UD-IQ4_XS. Also check EvalPlus and BFCL (both harnesses exist) against
  llama.cpp UD-IQ4_XS, paired McNemar, as flashrt did for Flash-Next.

### Phase 3: decode speed
- nsys per decode window -> time per kernel vs bytes moved; work the list from the top.
- Dense formats: GDN/attention projections and LM head format chosen by KLD x bandwidth.
- Fused 256x8 route (+ shared expert) kernel; whole-step CUDA graph (exists).
- MTP: head experts at Q2_0/Q4_0, a trimmed draft vocab (`--draft-vocab`, exists), and
  **retune spec depth**: with resident experts deeper windows (3-4 drafts) should pay, unlike
  Flash-Next's 2.
- **Gate per change:** teacher-forced A/B (`fr_bench --teacher`), KLD where outputs change.

### Phase 4: prefill and 256K context
- Chunked prefill with resident experts (no per-layer expert streaming needed: simpler and
  faster than Flash-Next's path); chunk length from free VRAM.
- Host KV + hot set at 256K; prefix reuse across turns (exists).
- **Gate:** window 9 end to end, time to first token at 250K, NIAH spot-check.

### Phase 5: serve it
- flashrt-server on the new model: server_smoke, agent trace, EvalPlus/BFCL rerun.
- systemd unit; decide whether it replaces Flash-Next as cooper's default (both cannot be
  resident at once: 64 GB RAM, one GPU).
- README/sweet-spots rows with evidence folders; a `rtx5080-llm-configs` entry for the
  llama.cpp baseline.

### Phase 6 (optional): vision
- CPU vision tower (mmproj F16, as in the reference) and interleaved mRoPE positions for image
  tokens; vendor llama.cpp's mtmd where licence allows.

## 5. Targets *(est.)*
- Ceiling: ~600 tok/s plain decode from bandwidth (see 2). A realistic first target is the
  reference's 3090 numbers on a smaller card: **>=180 tok/s plain, >=280 with MTP, at 1K**,
  then hold most of it to 250K. Phase 0 replaces these with numbers against measured baselines.

## 6. Risks
- **Quality at ~3 bpw** on a 3B-active model is the main risk; S3 and the KLD gate exist for it.
- llama.cpp's qwen4 support is one day old: the reference itself may have bugs. Cross-check
  the first tokens against a second implementation (Q8_0 in llama.cpp vs the FP8 HF weights
  in vLLM/transformers on CPU if feasible).
- Cooper's Flash-Next server is down during measurement windows.
- Disk: ~90 GB of 180 GB free for downloads plus packs.
- Per-expert mixed precision complicates grouped kernels (two formats per layer launch).
