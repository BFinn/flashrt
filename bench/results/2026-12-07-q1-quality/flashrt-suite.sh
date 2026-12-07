#!/bin/bash
# q1: the quality suite through the live flashrt-server (Qwen3.8-Flash-Next GSQ-RCO Q2_0, MTP spec 2,
# as deployed, port 8082), after AIME 2025 (aime_eval.py, started separately): HumanEval+ and MBPP+
# (EvalPlus), GSM8K (first 500), BFCL single-turn (60 per category). Greedy, thinking off.
set -u
cd $BENCH/q1
K=$HOME/.config/flashrt/api-key
U=http://127.0.0.1:8082
P=$BENCH/evalplus-venv/bin/python
while pgrep -f "aime_eval.py --url $U" > /dev/null; do sleep 30; done
echo "START $(date +%T)"
for ds in humaneval mbpp; do
  $P evalplus_eval.py --url $U --api-key-file $K --dataset $ds --out flashrt-$ds.jsonl --label flashrt-$ds > flashrt-$ds.out 2>&1
  $P evalplus_eval.py --score flashrt-$ds.jsonl --dataset $ds 2>&1 | tail -2
done
echo "evalplus done $(date +%T)"
python3 gsm8k_eval.py --url $U --api-key-file $K --data $BENCH/gsm8k/test.jsonl --n 500 --out flashrt-gsm8k.jsonl --label flashrt > flashrt-gsm8k.out 2>&1
tail -3 flashrt-gsm8k.out; echo "gsm8k done $(date +%T)"
python3 bfcl_eval.py --url $U --key-file $K --data bfcl --max-per-cat 60 --out flashrt-bfcl.jsonl --label flashrt > flashrt-bfcl.out 2>&1
tail -3 flashrt-bfcl.out; echo "ALLDONE $(date +%T)"
