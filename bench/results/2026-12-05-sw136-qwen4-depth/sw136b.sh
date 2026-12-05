#!/bin/bash
# sw136b: after the fix for short prefills (batches under chunk_min, and a follow-up prompt's
# tail, ran the reference MoE path, which is Q2_0-only: every second turn of sw136's window 9
# and the server smoke's first request failed). Reruns sw136's steps 1 and 4, after
# bench/engine_smoke.py (plain and --faults). sw136's cold prefill and llama.cpp rows stand:
# the chunked prefill and the decode step did not change.
set -u
source $FLASHRT/bench/p0/lib.sh
M=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
V=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
SV=$B/server-target/release/flashrt-server
O=$BENCH/sw136; cd $O
NEED_RAM_GB=40 take_gpu

step "engine smoke"
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt > engine-smoke.txt 2>&1; echo "engine_smoke rc=$?"
tail -4 engine-smoke.txt; wait_vram
FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt --faults > engine-smoke-faults.txt 2>&1; echo "engine_smoke --faults rc=$?"
tail -4 engine-smoke-faults.txt; wait_vram

step "server smoke"
systemd-run --user --unit=fr-server-sw136 --collect -p MemoryMax=56G bash -c "$SV --model $M --port 8090 --engine $B/flashrt-engine \
  --engine-arg $M --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 --engine-arg --draft-vocab --engine-arg $V \
  --engine-arg --ctx --engine-arg 65536 > $O/server-b.log 2>&1"
ok=0
for i in $(seq 450); do
  if curl -sf http://127.0.0.1:8090/v1/models > /dev/null; then ok=1; break; fi
  sleep 2
done
echo "server ready=$ok after $((i * 2)) s"
[ $ok = 1 ] && timeout 1200 python3 $FLASHRT/bench/server_smoke.py --url http://127.0.0.1:8090 > $O/smoke-b.txt 2>&1; echo "smoke rc=$?"
tail -4 $O/smoke-b.txt
systemctl --user stop fr-server-sw136
wait_vram

step "window 9"
DB="python3 $FLASHRT/bench/flashrt_depthbench.py --engine $B/flashrt-engine --model $M --ids $FLASHRT/bench/reference/w9-ids.json --gen 384"
P(){ wait_vram; $DB --label sw136b-P-plain-r$1 --log $O/bP$1.log 2>&1 | tee -a $O/sw136b-w9.out; }
G(){ wait_vram; $DB --label sw136b-G-spec2-greedy-r$1 --log $O/bG$1.log -- --mtp $D --spec 2 --draft-vocab $V 2>&1 | tee -a $O/sw136b-w9.out; }
P 1; G 1; G 2; P 2; P 3; G 3
echo ALLDONE $(date +%T)
