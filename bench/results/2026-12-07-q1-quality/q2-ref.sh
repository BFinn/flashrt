#!/bin/bash
# q1, third arm: the same Q2_0 GGUF flashrt serves, on llama.cpp (the binary ref-suite.sh ran IQ4_XS
# with). Separates what 2-bit weights cost from what flashrt's kernels cost: (1) its KLD and PPL
# against the IQ4_XS base, (2) BFCL with the same harness and settings. After aime-long.sh; the live
# server is stopped for it and started again at the end.
set -u
source $FLASHRT/bench/p0/lib.sh
cd $BENCH/q1
while ! grep -q ALLDONE aime-long.out 2>/dev/null; do sleep 60; done
U=$HOME/src/llama.cpp-upstream/build/bin
M=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
C=$DATA/wikitext-2-raw/wiki.test.raw
O=$BENCH/q1; rm -f $O/ABORT
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'kill $SRV 2>/dev/null; trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
SRV=0
step "llama.cpp Q2_0 against the IQ4_XS base"
LD_LIBRARY_PATH=$U $U/llama-perplexity -m $M -f $C -c 8192 --chunks 2 --no-warmup -ngl 99 -ot "ffn_.*_exps=CPU" -fa on -t 12 -b 512 -ub 512 \
  --kl-divergence-base kl8k-iq4xs.bin --kl-divergence > q2llama-kld-vs-iq4xs.log 2>&1
grep -E "Mean PPL|Mean    KLD|Median  KLD|Same top" q2llama-kld-vs-iq4xs.log | head -6; check_abort
wait_vram
step "llama-server Q2_0"
LD_LIBRARY_PATH=$U $U/llama-server -m $M --jinja -ngl 99 -ot "ffn_.*_exps=CPU" -fa on -c 16384 --parallel 1 -t 12 -b 2048 -ub 512 \
  --host 127.0.0.1 --port 8282 --no-warmup > q2llama-server.log 2>&1 &
SRV=$!
for i in $(seq 600); do curl -sf 127.0.0.1:8282/health > /dev/null && break; sleep 2; done
curl -sf 127.0.0.1:8282/health > /dev/null || { echo "llama-server did not start"; exit 1; }
python3 bfcl_eval.py --url http://127.0.0.1:8282 --data bfcl --max-per-cat 60 --out q2llama-bfcl.jsonl --label q2llama > q2llama-bfcl.out 2>&1
tail -2 q2llama-bfcl.out
python3 bfcl_eval.py --compare flashrt-bfcl.jsonl q2llama-bfcl.jsonl | grep -v "^items right"
python3 bfcl_eval.py --compare q2llama-bfcl.jsonl ref-bfcl.jsonl | grep -v "^items right"
echo ALLDONE $(date +%T)
