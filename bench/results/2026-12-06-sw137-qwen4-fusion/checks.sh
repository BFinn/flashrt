#!/bin/bash
# sw137 checks on the working build: engine smoke (plain, MTP, reuse, faults), repro3, server smoke
set -u
source $FLASHRT/bench/p0/lib.sh
M=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
V=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
SV=$B/server-target/release/flashrt-server
TAG=${1:-a}
O=$BENCH/sw137; cd $O
NEED_RAM_GB=40 take_gpu
step "engine smoke"
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt > engine-smoke-$TAG.txt 2>&1; echo "engine_smoke rc=$?"
wait_vram
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt -- --mtp $D --spec 2 --draft-vocab $V > engine-smoke-mtp-$TAG.txt 2>&1; echo "engine_smoke mtp rc=$?"
wait_vram
FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt --reuse --n 9000 -- --prefill-chunk 2048 --ckpt-interval 2048 > engine-smoke-reuse-$TAG.txt 2>&1; echo "engine_smoke --reuse rc=$?"
wait_vram
FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt --faults -- --ctx 8192 --prefill-chunk 512 > engine-smoke-faults-$TAG.txt 2>&1; echo "engine_smoke --faults rc=$?"
wait_vram
step "repro3"
for v in "1055 2000" "1055 32793"; do FIRST0=1 timeout 300 python3 $FLASHRT/bench/results/2026-12-05-sw136-qwen4-depth/repro3.py $B/flashrt-engine $M $FLASHRT/bench/reference/w9-ids.json $v 2>/dev/null | tail -1; wait_vram; done
step "server smoke"
systemd-run --user --unit=fr-server-sw137 --collect -p MemoryMax=56G bash -c "$SV --model $M --port 8090 --engine $B/flashrt-engine \
  --engine-arg $M --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 --engine-arg --draft-vocab --engine-arg $V \
  --engine-arg --ctx --engine-arg 65536 > $O/server-$TAG.log 2>&1"
ok=0
for i in $(seq 450); do
  if curl -sf http://127.0.0.1:8090/v1/models > /dev/null; then ok=1; break; fi
  sleep 2
done
echo "server ready=$ok after $((i * 2)) s"
[ $ok = 1 ] && timeout 1200 python3 $FLASHRT/bench/server_smoke.py --url http://127.0.0.1:8090 > $O/smoke-$TAG.txt 2>&1; echo "smoke rc=$?"
tail -4 $O/smoke-$TAG.txt
systemctl --user stop fr-server-sw137
