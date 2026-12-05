#!/bin/bash
# sw136e: the build as committed. As sw136d, with the tail back on fast-path batches after the expert
# cache returns (sw136d ran it as one more chunk: +0.2 s per prompt, every layer's experts streamed
# again for a few tokens); chunk steps stay chunks however short. Plus repro3.py's two cases.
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
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt > engine-smoke-e.txt 2>&1; echo "engine_smoke rc=$?"
tail -4 engine-smoke-e.txt; wait_vram
FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt --faults -- --ctx 8192 --prefill-chunk 512 > engine-smoke-faults-e.txt 2>&1; echo "engine_smoke --faults rc=$?"
tail -4 engine-smoke-faults-e.txt; wait_vram
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt -- --mtp $D --spec 2 --draft-vocab $V > engine-smoke-mtp-e.txt 2>&1; echo "engine_smoke mtp rc=$?"
tail -4 engine-smoke-mtp-e.txt; wait_vram
FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt --reuse --n 9000 -- --prefill-chunk 2048 --ckpt-interval 2048 > engine-smoke-reuse-e.txt 2>&1; echo "engine_smoke --reuse rc=$?"
tail -2 engine-smoke-reuse-e.txt; wait_vram

step "repro3 (sw136b's crash)"
for v in "1055 2000" "1055 32793"; do FIRST0=1 timeout 300 python3 $FLASHRT/bench/results/2026-12-05-sw136-qwen4-depth/repro3.py $B/flashrt-engine $M $FLASHRT/bench/reference/w9-ids.json $v 2>/dev/null | tail -1; wait_vram; done

step "server smoke"
systemd-run --user --unit=fr-server-sw136 --collect -p MemoryMax=56G bash -c "$SV --model $M --port 8090 --engine $B/flashrt-engine \
  --engine-arg $M --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 --engine-arg --draft-vocab --engine-arg $V \
  --engine-arg --ctx --engine-arg 65536 > $O/server-e.log 2>&1"
ok=0
for i in $(seq 450); do
  if curl -sf http://127.0.0.1:8090/v1/models > /dev/null; then ok=1; break; fi
  sleep 2
done
echo "server ready=$ok after $((i * 2)) s"
[ $ok = 1 ] && timeout 1200 python3 $FLASHRT/bench/server_smoke.py --url http://127.0.0.1:8090 > $O/smoke-e.txt 2>&1; echo "smoke rc=$?"
tail -4 $O/smoke-e.txt
systemctl --user stop fr-server-sw136
wait_vram

step "window 9"
DB="python3 $FLASHRT/bench/flashrt_depthbench.py --engine $B/flashrt-engine --model $M --ids $FLASHRT/bench/reference/w9-ids.json --gen 384"
P(){ wait_vram; $DB --label sw136e-P-plain-r$1 --log $O/eP$1.log 2>&1 | tee -a $O/sw136e-w9.out; }
G(){ wait_vram; $DB --label sw136e-G-spec2-greedy-r$1 --log $O/eG$1.log -- --mtp $D --spec 2 --draft-vocab $V 2>&1 | tee -a $O/sw136e-w9.out; }
P 1; G 1; G 2; P 2; P 3; G 3
echo ALLDONE $(date +%T)
