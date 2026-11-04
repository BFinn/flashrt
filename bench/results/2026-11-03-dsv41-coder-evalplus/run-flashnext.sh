#!/bin/sh
# Qwen3.8-Flash-Next GSQ-RCO Q2_0 through the deployed flashrt-server (port 8082): HumanEval+ then MBPP+, then scoring.
# $BENCH/evalplus-venv holds evalplus 0.3.1; KEY_FILE is the server's API key file.
set -eu
P=$BENCH/evalplus-venv/bin/python
E=$FLASHRT/bench/evalplus_eval.py
for ds in humaneval mbpp; do
  $P $E --url http://127.0.0.1:8082 --api-key-file "$KEY_FILE" --dataset $ds --out flashnext-$ds.jsonl --label flashnext-$ds
  $P $E --score flashnext-$ds.jsonl --dataset $ds 2>&1 | tail -1
done
