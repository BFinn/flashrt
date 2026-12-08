#!/bin/bash
# Phase-aware sampling (answer_temperature, branch phase-sampling) on Qwen4-35B-A3B UD-IQ4_XS: the
# checks, then AIME 2025 with the reasoning at 0.9 and the answer at 0.9 / 0.6 (the q1 run's
# q4-aime.jsonl is the 1.0 / 1.0 arm: same build otherwise, prompt, seeds, budget). First,
# Qwen4's wikitext-2 perplexity on q1's protocol, to compare with Flash-Next's. The live server is
# stopped for the window and started again at the end.
set -u
source $FLASHRT/bench/p0/lib.sh
PS=$HOME/src/flashrt-ps
B=$PS/build
SV=$PS/server/target/release/flashrt-server
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
C=$DATA/wikitext-2-raw/wiki.test.raw
L=$LLAMA_CPP/build/bin
U=http://127.0.0.1:8090
O=$BENCH/ps; mkdir -p $O; rm -f $O/ABORT; cd $O
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'systemctl --user stop fr-server-ps 2>/dev/null; trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT

step "Qwen4 IQ4_XS wikitext-2 perplexity (llama.cpp, 8,192-token chunks, 2 chunks; q1's protocol)"
LD_LIBRARY_PATH=$L timeout 1800 $L/llama-perplexity -m $Q -f $C -c 8192 --chunks 2 --no-warmup -ngl 99 -ot "ffn_.*_exps=CPU" -fa on -t 12 \
  -b 512 -ub 512 > q4-ppl.log 2>&1
grep -E "Final estimate" q4-ppl.log; wait_vram; check_abort

step "GPU ctest and engine smoke (the phase-sampling build)"
( cd $B && FLASHRT_TEST_MODEL=$FN timeout 1800 ctest 2>&1 | tail -3 )
timeout 900 python3 $PS/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt > engine-smoke.txt 2>&1; echo "engine_smoke rc=$?"
wait_vram
timeout 900 python3 $PS/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt -- --mtp $D --spec 2 --draft-vocab $R > engine-smoke-mtp.txt 2>&1; echo "engine_smoke mtp rc=$?"
wait_vram; check_abort

step "flashrt-server (phase-sampling build), Qwen4 MTP spec 2 (MemoryMax=56G)"
systemd-run --user --unit=fr-server-ps --collect -p MemoryMax=56G bash -c "$SV --model $Q --host 127.0.0.1 --port 8090 \
  --engine $B/flashrt-engine --engine-arg $Q --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 \
  --engine-arg --draft-vocab --engine-arg $R --engine-arg --ctx --engine-arg 139264 > $O/server.log 2>&1"
ok=0
for i in $(seq 450); do curl -sf $U/v1/models > /dev/null && { ok=1; break; }; sleep 2; done
echo "server ready=$ok after $((i * 2)) s"; [ $ok = 1 ] || exit 1
timeout 1200 python3 $PS/bench/server_smoke.py --url $U > server-smoke.txt 2>&1; echo "server_smoke rc=$?"; tail -1 server-smoke.txt
timeout 3600 python3 $PS/bench/results/2026-12-08-phase-sampling/switch_check.py --url $U --q4-aime $BENCH/q1/q4-aime.jsonl \
  --aime-data $BENCH/q1/aime2025 > switch-check.txt 2>&1; rc=$?
cat switch-check.txt; [ $rc = 0 ] || { echo "switch check failed; no ablation"; exit 1; }
check_abort

for arm in "t09 0.9" "t09a06 0.9 0.6"; do
  set -- $arm
  step "AIME 2025, reasoning $2, answer ${3:-$2}, 131,072-token budget"
  python3 $PS/bench/aime_eval.py --url $U --data $BENCH/q1/aime2025 --out q4-aime-$1.jsonl --samples 4 --max-tokens 131072 \
    --temperature $2 ${3:+--answer-temperature $3} > q4-aime-$1.out 2>&1
  python3 $PS/bench/aime_eval.py --score q4-aime-$1.jsonl; check_abort
done
echo "ALLDONE $(date +%T)"
