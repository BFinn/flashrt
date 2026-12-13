#!/bin/bash
# sw151 window 1: adaptive MTP draft depth (--spec-adapt) for Flash-Next, on sw150's corpora.
# Part A, gates on the new build: ctest with the GPU tests; engine_smoke plain, MTP spec 2 (the
# default path: same tokens as before), --reuse, and MTP --spec 5 --spec-adapt.
# Part B, forced replays (sw150's traces), one engine process per run under MemoryMax=56G, order
# spec2, adapt5, spec4, spec5, spec5, spec4, adapt5, spec2. adapt5: --spec 5 --spec-adapt (the
# default cost 0.38).
set -u
source $FLASHRT/bench/p0/lib.sh
M=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
D=$DATA/flashnext-gsq-q2_0/mtp-Flash-Next-Q8_0-noembd.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
E=$FLASHRT/build/flashrt-engine
B=$FLASHRT/bench
T=$BENCH/sw150/traces
O=$BENCH/sw151/w1; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
MEM="systemd-run --user --scope --quiet -p MemoryMax=56G"

step "A1 GPU ctest"
( cd $FLASHRT/build && FLASHRT_TEST_MODEL=$M timeout 1800 ctest 2>&1 | grep -E "tests passed|tests failed|Failed|\*\*\*" | head -5 )
check_abort
step "A2 engine smoke"
for arm in "plain:" "mtp2:--mtp $D --spec 2 --draft-vocab $R" "adapt5:--mtp $D --spec 5 --spec-adapt --draft-vocab $R"; do
  n=${arm%%:*}; a=${arm#*:}
  timeout 900 $MEM python3 $B/engine_smoke.py $E $M --ids $BENCH/sw134/wiki.ids.txt -- $a > $O/smoke-$n.txt 2>&1; echo "engine_smoke $n rc=$?"
  wait_vram
done
FLASHRT_TEST_HOOKS=1 timeout 900 $MEM python3 $B/engine_smoke.py $E $M --ids $BENCH/sw134/wiki.ids.txt --reuse --n 9000 -- --prefill-chunk 2048 --ckpt-interval 2048 \
  > $O/smoke-reuse.txt 2>&1; echo "engine_smoke --reuse rc=$?"
wait_vram; check_abort

CORPORA="--corpus code=$T/code --corpus tools=$T/tools --corpus agent=$T/agent --corpus reasoning=$T/reasoning"
run=0
for arm in spec2 adapt5 spec4 spec5 spec5 spec4 adapt5 spec2; do
  run=$((run + 1))
  case $arm in
    spec*) args="--mtp $D --spec ${arm#spec} --draft-vocab $R" ;;
    adapt5) args="--mtp $D --spec 5 --spec-adapt --draft-vocab $R" ;;
  esac
  step "B run $run: $arm, forced, all corpora"
  f=$O/replay-$arm-r$run
  timeout 3600 $MEM python3 $B/spec_replay.py $E $M $CORPORA --label $arm --out $f.jsonl --engine-log $f.err -- $args > $f.txt 2>&1
  rc=$?; echo "rc=$rc"; tail -6 $f.txt
  grep -E "expert cache" $f.err | head -1
  wait_vram
  [ $rc = 0 ] || { echo "run $run failed; stopping"; exit 1; }
  check_abort
done
python3 $B/spec_sum.py --base spec2 $O/replay-*-r*.jsonl > $O/spec-sum.txt 2>&1; echo "spec_sum rc=$?"
python3 $B/spec_sum.py --base spec2 --md $O/replay-*-r*.jsonl > $O/spec-sum.md 2>&1
cat $O/spec-sum.txt
echo "ALLDONE $(date +%T)"
