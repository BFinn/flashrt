#!/bin/bash
# q1: the AIME 2025 samples cut at 32,768 tokens (aime-flashrt.jsonl), again with the same seeds and a
# 131,072-token budget, through the live server once ref-suite.sh has given it back.
set -u
cd $BENCH/q1
K=$HOME/.config/flashrt/api-key
U=http://127.0.0.1:8082
while ! grep -q RESTARTED_LIVE ref-suite.out 2>/dev/null; do sleep 60; done
for i in $(seq 900); do curl -sf $U/health > /dev/null && break; sleep 2; done
echo "START $(date +%T)"
python3 aime_eval.py --url $U --api-key-file $K --data aime2025 --rerun-cut aime-flashrt.jsonl --out aime-flashrt-128k.jsonl \
  --max-tokens 131072
python3 aime_eval.py --score aime-flashrt.jsonl aime-flashrt-128k.jsonl
echo "ALLDONE $(date +%T)"
