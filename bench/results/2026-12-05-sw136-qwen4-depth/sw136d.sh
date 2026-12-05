#!/bin/bash
# sw136d: the final build of 2026-12-05 (each chunked prefill step a chunk for non-Q2_0 experts, the
# tail included; short prefills on the fast path; the server opens reasoning after a bare
# "<think>"). Server unit tests, then sw136c's steps with engine_smoke --reuse added.
set -u
source $FLASHRT/bench/p0/lib.sh
M=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
V=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
SV=$B/server-target/release/flashrt-server
O=$BENCH/sw136; cd $O
step "server build and tests"
CARGO_TARGET_DIR=$B/server-target nice cargo build --release --manifest-path $FLASHRT/server/Cargo.toml > server-build-d.log 2>&1; echo "cargo build rc=$?"
CARGO_TARGET_DIR=$B/server-target nice cargo test --release --manifest-path $FLASHRT/server/Cargo.toml > server-test-d.log 2>&1; echo "cargo test rc=$?"
grep -E "^test result" server-test-d.log
NEED_RAM_GB=40 take_gpu

step "engine smoke"
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt > engine-smoke-d.txt 2>&1; echo "engine_smoke rc=$?"
tail -4 engine-smoke-d.txt; wait_vram
FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt --faults -- --ctx 8192 --prefill-chunk 512 > engine-smoke-faults-d.txt 2>&1; echo "engine_smoke --faults rc=$?"
tail -4 engine-smoke-faults-d.txt; wait_vram
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt -- --mtp $D --spec 2 --draft-vocab $V > engine-smoke-mtp-d.txt 2>&1; echo "engine_smoke mtp rc=$?"
tail -4 engine-smoke-mtp-d.txt; wait_vram
FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $M --ids $BENCH/sw134/wiki.ids.txt --reuse --n 9000 -- --prefill-chunk 2048 --ckpt-interval 2048 > engine-smoke-reuse-d.txt 2>&1; echo "engine_smoke --reuse rc=$?"
tail -2 engine-smoke-reuse-d.txt; wait_vram

step "server smoke"
systemd-run --user --unit=fr-server-sw136 --collect -p MemoryMax=56G bash -c "$SV --model $M --port 8090 --engine $B/flashrt-engine \
  --engine-arg $M --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 --engine-arg --draft-vocab --engine-arg $V \
  --engine-arg --ctx --engine-arg 65536 > $O/server-d.log 2>&1"
ok=0
for i in $(seq 450); do
  if curl -sf http://127.0.0.1:8090/v1/models > /dev/null; then ok=1; break; fi
  sleep 2
done
echo "server ready=$ok after $((i * 2)) s"
[ $ok = 1 ] && timeout 1200 python3 $FLASHRT/bench/server_smoke.py --url http://127.0.0.1:8090 > $O/smoke-d.txt 2>&1; echo "smoke rc=$?"
tail -4 $O/smoke-d.txt
systemctl --user stop fr-server-sw136
wait_vram

step "window 9"
DB="python3 $FLASHRT/bench/flashrt_depthbench.py --engine $B/flashrt-engine --model $M --ids $FLASHRT/bench/reference/w9-ids.json --gen 384"
P(){ wait_vram; $DB --label sw136d-P-plain-r$1 --log $O/dP$1.log 2>&1 | tee -a $O/sw136d-w9.out; }
G(){ wait_vram; $DB --label sw136d-G-spec2-greedy-r$1 --log $O/dG$1.log -- --mtp $D --spec 2 --draft-vocab $V 2>&1 | tee -a $O/sw136d-w9.out; }
P 1; G 1; G 2; P 2; P 3; G 3
echo ALLDONE $(date +%T)
