# DeepSeek-V4.1-Flash-1017 Coder vs Qwen3.8-Flash-Next on EvalPlus (2026-11-03)

**Question:** is DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder, streamed from the SSD by Strata, a better coding
model on the RTX 5080 box than the Flash-Next that flashrt serves?

**Answer:** no. The paired difference is not significant on either set. Flash-Next leans ahead on
HumanEval+. DeepSeek writes about twice as many tokens per answer and decodes about 6–7× slower.

## Arms

| | Flash-Next | DeepSeek Coder |
|---|---|---|
| Model | Qwen3.8-Flash-Next GSQ-RCO Q2_0, MTP draft | DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder IQ2_XXS (192 of 384 experts per layer kept) plus the Engram IQ4_NL n-gram table, 183 GB |
| Engine | flashrt-server (deployed unit), port 8082 | Strata 0.2.10, `strata-dsv41` built from source against CUDA 12.9 (`strata-launch.sh`), port 8080 |
| Settings | defaults | 16K context, `--speed full` (6 experts per token), vision off, DSpark not loaded (the engine decided: `strata-engine.log`) |
| Placement | all in VRAM | 911 of 7,680 experts in VRAM, a 44.8 GB RAM store of the hottest, the rest read from the NVMe |

Both arms used the same request: greedy (temperature 0), thinking off (`reasoning_effort: none` and
`enable_thinking: false`), max_tokens 2048, EvalPlus's instruction prompt, and `evalplus.sanitize` on the
answer. The client is `bench/evalplus_eval.py`. Scoring used evalplus 0.3.1.

## Quality (`run-flashnext.sh`, `run-dsv41coder.sh`, `*.scores.json`, `run-*.out`)

Wilson 95% intervals:

| | Flash-Next | DeepSeek Coder |
|---|---|---|
| HumanEval+ base | 158/164 = 96.3% (92.2–98.3) | 157/164 = 95.7% (91.5–97.9) |
| **HumanEval+ plus** | **154/164 = 93.9%** (89.1–96.7) | **148/164 = 90.2%** (84.7–93.9) |
| MBPP+ base | 345/378 = 91.3% (88.0–93.7) | 341/378 = 90.2% (86.8–92.8) |
| **MBPP+ plus** | **293/378 = 77.5%** (73.0–81.4) | **290/378 = 76.7%** (72.2–80.7) |
| Cut at max_tokens (HE / MBPP) | 1 / 2 | 3 / 7 |
| Mean completion tokens (HE / MBPP) | 258 / 145 | 384 / 286 |

Paired on plus tests, McNemar exact:

| Set | Both pass | Flash-Next only | DeepSeek only | Neither | p |
|---|---|---|---|---|---|
| HumanEval+ | 146 | 8 | 2 | 8 | 0.109 |
| MBPP+ | 274 | 19 | 16 | 69 | 0.736 |

`run-dsv41coder.out` lists the task ids of each discordant pair.

## Speed (`run-speed.sh`, `speed_probe.py`, `speed-*.jsonl`)

Streamed chat, 256 generated tokens, greedy, thinking off. Each prompt starts with a unique tag, so no
run reuses a cached prefix. Prefill is prompt tokens over time to first token. Decode is the tokens after
the first over the time after the first.

| Arm | Runs | ~50-token prompt: decode | ~5.1K: prefill / decode | ~10.2K: prefill / decode |
|---|---|---|---|---|
| Flash-Next, flashrt | 3 | 140–158 tok/s | 3,027–3,062 / 118–120 | 4,103–4,188 / 111–113 |
| DeepSeek, Engram on a USB HDD | 3 | 3.2–20.8 | 14.4 (cold) – 575 / 3.1–11.7 | 662–864 / 4.2–11.6 |
| DeepSeek, all files on the NVMe | 2 | 19.2–22.8 | 694–811 / 16.4–18.1 | 1,125–1,132 / 17.4–17.7 |

Notes on the speed runs:
- **USB arm:** the Engram table was first read from an exFAT USB HDD. It is read for every token, which
  made decode erratic and slow.
- **NVMe arm:** the evals ran with everything on the NVMe. The first 32 HumanEval+ tasks were generated
  with the USB layout, before the run was paused and resumed. Greedy outputs do not depend on placement.
- **Eval pace on the NVMe:** about 21 s per HumanEval+ task and 12 s per MBPP+ task (`run-dsv41coder.out`).

## Caveats

- **One quant:** the DeepSeek build is 2-bit and expert-pruned. A larger build does not fit this box's
  RAM and disk without more streaming, and was not tested.
- **Thinking off:** both models answered with thinking off. Thinking-on scores could rank them differently.
- **Prebuilt engine failed:** Strata's prebuilt engine needs a CUDA 13 driver and failed on driver 575
  ("CUDA driver version is insufficient"; that log was not kept), hence the source build.
- **Launch logs:** the first launch of the source build failed once with "no CUDA device" right after
  flashrt stopped (`strata-launch.out`). The relaunch worked (`strata-launch2.out`, USB layout), and so
  did the NVMe launch (`strata-launch3.out`). `strata-plan.out` is Strata's plan for the default 128K
  launch, which shows the placement it intended. `strata-engine.log` covers every eval request.
