# sw133: BFCL function calling, flashrt against llama.cpp (not run)

**Status: written 2026-10-19, never run.** No outputs exist on the measurement box; the folder holds
only the script. Kept so the run can be made as specified.

- `sw133.sh`: BFCL single-turn categories (`bench/bfcl_eval.py`, up to N=200 items per category,
  greedy, thinking off, max 1024 tokens), flashrt-server as deployed (MTP head, `--spec 2`, draft
  vocab, 16K context) against llama-server on the same GGUF (experts on the CPU, fp16 KV), then
  `--compare` (McNemar's paired test).
