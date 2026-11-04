#!/bin/sh
# Prefill and decode speed, prompts of ~50, ~5.1K and ~10.2K tokens, 256 generated tokens, greedy, thinking off.
set -eu
P=$BENCH/evalplus-venv/bin/python
$P speed_probe.py --url http://127.0.0.1:8082 --api-key-file "$KEY_FILE" --runs 3 --out speed-flashnext.jsonl --label flashnext
$P speed_probe.py --url http://127.0.0.1:8080 --runs 3 --out speed-dsv41coder.jsonl --label dsv41coder        # Engram on USB HDD
$P speed_probe.py --url http://127.0.0.1:8080 --runs 2 --out speed-dsv41coder.jsonl --label dsv41coder-nvme   # all files on NVMe
