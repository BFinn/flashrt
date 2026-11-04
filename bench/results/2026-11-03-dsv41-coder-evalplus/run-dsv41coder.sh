#!/bin/sh
# DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder (IQ2_XXS, 6 experts) through Strata 0.2.10 (strata-launch.sh), port 8080:
# HumanEval+ then MBPP+, scoring, and the paired comparison against run-flashnext.sh's outputs.
set -eu
P=$BENCH/evalplus-venv/bin/python
E=$FLASHRT/bench/evalplus_eval.py
for ds in humaneval mbpp; do
  $P $E --url http://127.0.0.1:8080 --dataset $ds --out dsv41coder-$ds.jsonl --label dsv41coder-$ds
  $P $E --score dsv41coder-$ds.jsonl --dataset $ds 2>&1 | tail -1
  $P $E --compare flashnext-$ds.jsonl dsv41coder-$ds.jsonl
done
