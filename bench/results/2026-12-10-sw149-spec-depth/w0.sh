#!/bin/bash
# sw149 window 0: Phase 0's gates. GPU ctest; engine smoke plain / MTP / reuse on the build before
# (BASE: the same commit without Phase 0) and on Phase 0's, whose requests must give the same
# tokens; server smoke with --trace-dir (traces with ids); spec_replay.py forced over those traces
# at spec 2 and 4, which must return exactly the forced ids; one --no-force run, for information.
set -u
source $FLASHRT/bench/p0/lib.sh
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
B=$FLASHRT/build
BASE=${BASE:?the base build directory}
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
SV=$FLASHRT/server/target/release/flashrt-server
I=$BENCH/sw134/wiki.ids.txt
O=$BENCH/sw149/w0; mkdir -p $O; rm -f $O/ABORT
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
# what must match between builds: everything but timings and the new drafts.kept
norm() { grep -vE "^ready after" "$1" | sed -E "s/[0-9]+\.[0-9]+/X/g; s/, 'kept': \[[0-9, ]*\]//g"; }

step "GPU ctest"
( cd $B && FLASHRT_TEST_MODEL=$FN ctest 2>&1 | tail -3 )
check_abort

step "engine smoke, base and Phase 0"
for arm in base new; do
  e=$B/flashrt-engine; [ $arm = base ] && e=$BASE/flashrt-engine
  timeout 900 python3 $FLASHRT/bench/engine_smoke.py $e $Q --ids $I > $O/smoke-plain-$arm.txt 2>&1; echo "$arm plain rc=$?"; wait_vram
  timeout 900 python3 $FLASHRT/bench/engine_smoke.py $e $Q --ids $I -- --mtp $D --spec 2 --draft-vocab $R > $O/smoke-mtp-$arm.txt 2>&1
  echo "$arm mtp rc=$?"; wait_vram
  FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $e $Q --ids $I --reuse --n 9000 -- --prefill-chunk 2048 \
    --ckpt-interval 2048 > $O/smoke-reuse-$arm.txt 2>&1; echo "$arm reuse rc=$?"; wait_vram
  check_abort
done
for k in plain mtp reuse; do
  cmp -s <(norm $O/smoke-$k-base.txt) <(norm $O/smoke-$k-new.txt) && echo "$k: same tokens and figures" || {
    echo "$k: DIFFER"; diff <(norm $O/smoke-$k-base.txt) <(norm $O/smoke-$k-new.txt) | head -20; }
done
grep -h "drafts" $O/smoke-mtp-new.txt | head -2

step "server smoke with --trace-dir"
rm -rf $O/traces
systemd-run --user --unit=fr-server-sw149 --collect -p MemoryMax=56G bash -c "$SV --model $Q --port 8090 --trace-dir $O/traces \
  --engine $B/flashrt-engine --engine-arg $Q --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 \
  --engine-arg --draft-vocab --engine-arg $R --engine-arg --ctx --engine-arg 65536 > $O/server.log 2>&1"
ok=0
for i in $(seq 450); do
  if curl -sf http://127.0.0.1:8090/v1/models > /dev/null; then ok=1; break; fi
  sleep 2
done
echo "server ready=$ok after $((i * 2)) s"
[ $ok = 1 ] && timeout 1200 python3 $FLASHRT/bench/server_smoke.py --url http://127.0.0.1:8090 > $O/server-smoke.txt 2>&1
echo "server smoke rc=$?"; tail -2 $O/server-smoke.txt
systemctl --user stop fr-server-sw149
wait_vram
python3 - "$O"/traces/trace-*.jsonl <<'EOF'
import json, sys
n = ids = 0
for f in sys.argv[1:]:
    for line in open(f):
        t = json.loads(line)
        n += 1
        ids += bool(t["prompt"].get("ids")) and len(t["prompt"]["ids"]) == t["prompt"]["tokens"] and isinstance(t["output"].get("ids"), list)
print(f"traces: {n} lines, {ids} with prompt ids of the right length and output ids")
EOF
check_abort

step "spec_replay.py: forced at spec 2 and 4, then greedy without forcing"
for k in 2 4; do
  timeout 1800 python3 $FLASHRT/bench/spec_replay.py $B/flashrt-engine $Q --corpus smoke=$O/traces --label spec$k \
    --out $O/replay-spec$k.jsonl --engine-log $O/replay-spec$k.err -- --mtp $D --spec $k --draft-vocab $R --ctx 65536 > $O/replay-spec$k.txt 2>&1
  echo "spec$k forced rc=$?"; tail -4 $O/replay-spec$k.txt; wait_vram
done
timeout 1800 python3 $FLASHRT/bench/spec_replay.py $B/flashrt-engine $Q --corpus smoke=$O/traces --label spec2-noforce --no-force \
  --out $O/replay-noforce.jsonl --engine-log $O/replay-noforce.err -- --mtp $D --spec 2 --draft-vocab $R --ctx 65536 > $O/replay-noforce.txt 2>&1
echo "no-force rc=$?"; tail -2 $O/replay-noforce.txt; wait_vram
python3 $FLASHRT/bench/spec_sum.py $O/replay-spec2.jsonl $O/replay-spec4.jsonl > $O/spec-sum.txt 2>&1; echo "spec_sum rc=$?"
echo "ALLDONE $(date +%T)"
