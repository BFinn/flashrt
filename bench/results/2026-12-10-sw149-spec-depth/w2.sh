#!/bin/bash
# sw149 window 2: the depth curve. spec_replay.py, forced, over W1's four corpora at spec 7 and
# spec 2, one engine process per run, order 7 2 2 7 (each arm runs first once and last once).
# spec_sum.py turns spec 7's drafts.kept into P(L >= j) and predicted tokens per round per K, and
# fits ms per round through spec 2 and spec 7. Context as W1's server: 131,072.
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
E=$FLASHRT/build/flashrt-engine
T=$BENCH/sw149/traces
O=$BENCH/sw149/w2; mkdir -p $O; rm -f $O/ABORT
CORPORA="--corpus code=$T/code --corpus tools=$T/tools --corpus agent=$T/agent --corpus reasoning=$T/reasoning"
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT

run=0
for k in 7 2 2 7; do
  run=$((run + 1))
  step "run $run: spec $k, forced, all corpora"
  f=$O/replay-spec$k-r$run
  timeout 3600 python3 $FLASHRT/bench/spec_replay.py $E $Q $CORPORA --label spec$k --out $f.jsonl --engine-log $f.err \
    -- --mtp $D --spec $k --draft-vocab $R --ctx 131072 > $f.txt 2>&1
  rc=$?; echo "rc=$rc"; tail -6 $f.txt
  grep -E "expert cache|slots" $f.err | head -1
  wait_vram
  [ $rc = 0 ] || { echo "run $run failed; stopping"; exit 1; }
  check_abort
done
python3 $FLASHRT/bench/spec_sum.py $O/replay-spec*-r*.jsonl > $O/spec-sum.txt 2>&1; echo "spec_sum rc=$?"
python3 $FLASHRT/bench/spec_sum.py --md $O/replay-spec*-r*.jsonl > $O/spec-sum.md 2>&1
cat $O/spec-sum.txt
echo "ALLDONE $(date +%T)"
