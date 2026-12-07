#!/bin/bash
# q1 reference arm: Qwen3.8-Flash-Next UD-IQ4_XS (Unsloth's 4-bit, 93 GB; the original BF16 is not on
# the box) on llama.cpp, the same harnesses and settings as flashrt-suite.sh. The live server is
# stopped for it (take_gpu) and started again at the end. First: wikitext-2 perplexity base logits
# from IQ4_XS (the KLD gate's protocol: 8,192-token chunks, 2 chunks) and flashrt's Q2_0 scored
# against them.
set -u
source $FLASHRT/bench/p0/lib.sh
cd $BENCH/q1
while ! grep -q ALLDONE flashrt-suite.out 2>/dev/null; do sleep 60; done
while pgrep -f "cp $EXT/ai-models/qwen3.8-flash-next" > /dev/null; do sleep 60; done
U=$HOME/src/llama.cpp-upstream/build/bin
M=$HOME/ai-models/flashnext-ud-iq4_xs/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
C=$DATA/wikitext-2-raw/wiki.test.raw
B=$FLASHRT/build-qwen4
P=$BENCH/evalplus-venv/bin/python
O=$BENCH/q1; rm -f $O/ABORT
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'kill $SRV 2>/dev/null; trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
SRV=0
step "IQ4_XS perplexity and KLD base (llama.cpp, f16 KV)"
LD_LIBRARY_PATH=$U $U/llama-perplexity -m $M -f $C -c 8192 --chunks 2 --no-warmup -ngl 99 -ot "ffn_.*_exps=CPU" -fa on -t 12 -b 512 -ub 512 \
  --kl-divergence-base kl8k-iq4xs.bin > ref-ppl.log 2>&1
grep -E "Final estimate|PPL" ref-ppl.log | tail -2; check_abort
step "flashrt Q2_0 against the IQ4_XS base"
$B/fr_kld $FN kl8k-iq4xs.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 > flashrt-kld-vs-iq4xs.log 2>&1
grep -E "KLD mean|PPL|top" flashrt-kld-vs-iq4xs.log | head -6; check_abort
wait_vram
step "llama-server IQ4_XS"
LD_LIBRARY_PATH=$U $U/llama-server -m $M --jinja -ngl 99 -ot "ffn_.*_exps=CPU" -fa on -c 16384 --parallel 1 -t 12 -b 2048 -ub 512 \
  --host 127.0.0.1 --port 8282 --no-warmup > ref-server.log 2>&1 &
SRV=$!
for i in $(seq 600); do curl -sf 127.0.0.1:8282/health > /dev/null && break; sleep 2; done
curl -sf 127.0.0.1:8282/health > /dev/null || { echo "llama-server did not start"; exit 1; }
R=http://127.0.0.1:8282
for ds in humaneval mbpp; do
  $P evalplus_eval.py --url $R --dataset $ds --out ref-$ds.jsonl --label ref-$ds > ref-$ds.out 2>&1
  $P evalplus_eval.py --score ref-$ds.jsonl --dataset $ds 2>&1 | tail -2; check_abort
done
python3 gsm8k_eval.py --url $R --data $BENCH/gsm8k/test.jsonl --n 200 --out ref-gsm8k.jsonl --label ref > ref-gsm8k.out 2>&1
tail -2 ref-gsm8k.out; check_abort
python3 bfcl_eval.py --url $R --data bfcl --max-per-cat 60 --out ref-bfcl.jsonl --label ref > ref-bfcl.out 2>&1
tail -2 ref-bfcl.out
echo ALLDONE $(date +%T)
