#!/bin/bash
# sw154 window 1, Flash-Next: the confident prefix with a draft chain that stops at the first step
# the rule would not verify (one host sync per step), at P = 0.6 and 0.8, against spec 2 (live)
# and spec 3; P = 0.8 also with the chain drafting all 7 (FLASHRT_STOP_DRAFT_ALL=1, sw153's
# behaviour), the early-stop A/B. Sampled arms (temperature 1.0, top-p 0.95, top-k 20, as ~28% of
# the live server's requests): spec 2 and P = 0.8, seeds 1 and 2.
# Part A, gates: GPU ctest; engine_smoke MTP spec 2, P = 0.8 (sampled requests), --reuse.
# Part B: replays of sw150's traces, one engine process per run under MemoryMax=56G, every run
# with FLASHRT_ROUND_LOG=1.
set -u
source $FLASHRT/bench/p0/lib.sh
M=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
D=$DATA/flashnext-gsq-q2_0/mtp-Flash-Next-Q8_0-noembd.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
E=$FLASHRT/build/flashrt-engine
B=$FLASHRT/bench
T=$BENCH/sw150/traces
O=$BENCH/sw154/w1; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
MEM="systemd-run --user --scope --quiet -p MemoryMax=56G"

step "A1 GPU ctest"
( cd $FLASHRT/build && FLASHRT_TEST_MODEL=$M timeout 1800 ctest 2>&1 | grep -E "tests passed|tests failed|Failed|\*\*\*" | head -5 )
check_abort
step "A2 engine smoke"
for arm in "mtp2:--mtp $D --spec 2 --draft-vocab $R" "cum80e:--mtp $D --spec 7 --spec-stop 0.8 --draft-vocab $R"; do
  n=${arm%%:*}; a=${arm#*:}
  FLASHRT_ROUND_LOG=1 timeout 900 $MEM python3 $B/engine_smoke.py $E $M --ids $BENCH/sw134/wiki.ids.txt -- $a > $O/smoke-$n.txt 2>&1; rc=$?; echo "engine_smoke $n rc=$rc"
  wait_vram
  [ $rc = 0 ] || { echo "smoke $n failed; stopping"; exit 1; }
done
FLASHRT_TEST_HOOKS=1 timeout 900 $MEM python3 $B/engine_smoke.py $E $M --ids $BENCH/sw134/wiki.ids.txt --reuse --n 9000 -- --prefill-chunk 2048 --ckpt-interval 2048 \
  > $O/smoke-reuse.txt 2>&1; echo "engine_smoke --reuse rc=$?"
wait_vram; check_abort

CORPORA="--corpus code=$T/code --corpus tools=$T/tools --corpus agent=$T/agent --corpus reasoning=$T/reasoning"
run=0
for arm in spec2 cum80e cum60e cum80all spec3 sspec2:1 scum80e:1 scum80e:2 sspec2:2 spec3 cum80all cum60e cum80e spec2; do
  run=$((run + 1))
  seed=${arm#*:}; [ "$seed" = "$arm" ] && seed=""; arm=${arm%%:*}
  env=""; mode=""
  [ -n "$seed" ] && mode="--sampled $seed --temp 1.0 --top-p 0.95 --top-k 20"
  base=$arm; [ -n "$seed" ] && base=${arm#s}
  case $base in
    spec2) args="--mtp $D --spec 2 --draft-vocab $R" ;;
    spec3) args="--mtp $D --spec 3 --draft-vocab $R" ;;
    cum60e) args="--mtp $D --spec 7 --spec-stop 0.6 --draft-vocab $R" ;;
    cum80e) args="--mtp $D --spec 7 --spec-stop 0.8 --draft-vocab $R" ;;
    cum80all) args="--mtp $D --spec 7 --spec-stop 0.8 --draft-vocab $R"; env="FLASHRT_STOP_DRAFT_ALL=1" ;;
    *) echo "unknown arm $arm"; exit 1 ;;
  esac
  step "B run $run: $arm ${mode:-forced} ${env}, all corpora"
  f=$O/replay-$arm-r$run; [ -n "$seed" ] && f=$O/sampled-$arm-r$run
  env FLASHRT_ROUND_LOG=1 $env timeout 3600 $MEM python3 $B/spec_replay.py $E $M $CORPORA --label $arm $mode --out $f.jsonl --engine-log $f.err -- $args > $f.txt 2>&1
  rc=$?; echo "rc=$rc"; tail -6 $f.txt
  wait_vram
  [ $rc = 0 ] || { echo "run $run failed; stopping"; exit 1; }
  check_abort
done
python3 $B/spec_sum.py --base spec2 $O/replay-*-r*.jsonl > $O/spec-sum.txt 2>&1; echo "spec_sum rc=$?"
python3 $B/spec_sum.py --base sspec2 $O/sampled-*-r*.jsonl > $O/spec-sum-sampled.txt 2>&1
cat $O/spec-sum.txt $O/spec-sum-sampled.txt
echo "ALLDONE $(date +%T)"
