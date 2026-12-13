#!/bin/bash
# sw152 window 1: the fused hc mix and GDN kernels for verify windows of 5-8 tokens (were 4), on
# Flash-Next. FLASHRT_WIN_FUSED8=0 restores the old limit in the same build (the "o" arms).
# Part A, gates: ctest with the GPU tests (test_hc_decode now T = 1..8); engine_smoke plain, MTP
# spec 2, MTP spec 5 adaptive, --reuse. Then the KLD gate on Flash-Next's verify windows: window 6
# with and without, and window 3 (a path this change does not touch; sw147: 0.008692).
# Part B, forced replays on sw150's traces, one engine process per run under MemoryMax=56G:
# spec4f spec4o spec5f adapt5 adapt5c50 spec3 adapt5c50 adapt5 spec4o spec4f.
# f: fused up to 8 (the new default); o: FLASHRT_WIN_FUSED8=0. adapt5: --spec 5 --spec-adapt
# (cost 0.38); adapt5c50: the same with --spec-cost 0.5.
set -u
source $FLASHRT/bench/p0/lib.sh
M=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
D=$DATA/flashnext-gsq-q2_0/mtp-Flash-Next-Q8_0-noembd.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
E=$FLASHRT/build/flashrt-engine
B=$FLASHRT/bench
T=$BENCH/sw150/traces
O=$BENCH/sw152/w1; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
MEM="systemd-run --user --scope --quiet -p MemoryMax=56G"

step "A1 GPU ctest"
( cd $FLASHRT/build && FLASHRT_TEST_MODEL=$M timeout 1800 ctest 2>&1 | grep -E "tests passed|tests failed|Failed|\*\*\*" | head -5 )
( cd $FLASHRT/build && ./test_hc_decode > $O/test_hc_decode.txt 2>&1; echo "test_hc_decode rc=$?"; grep -E "^n |^T " $O/test_hc_decode.txt )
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

step "A3 KLD, Flash-Next verify windows"
for kv in "win6f:6:1" "win6o:6:0" "win3:3:1"; do
  n=${kv%%:*}; r=${kv#*:}; w=${r%%:*}; f8=${r#*:}
  FLASHRT_WIN_FUSED8=$f8 timeout 1800 $MEM $FLASHRT/build/fr_kld $M $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --window $w \
    > $O/kld-$n.log 2>&1; echo "kld $n rc=$?: $(grep "KLD mean" $O/kld-$n.log)"
  wait_vram; check_abort
done

CORPORA="--corpus code=$T/code --corpus tools=$T/tools --corpus agent=$T/agent --corpus reasoning=$T/reasoning"
run=0
for arm in spec4f spec4o spec5f adapt5 adapt5c50 spec3 adapt5c50 adapt5 spec4o spec4f; do
  run=$((run + 1))
  f8=1
  case $arm in
    spec*f) args="--mtp $D --spec $(echo $arm | tr -dc 0-9) --draft-vocab $R" ;;
    spec*o) args="--mtp $D --spec $(echo $arm | tr -dc 0-9) --draft-vocab $R"; f8=0 ;;
    spec3) args="--mtp $D --spec 3 --draft-vocab $R" ;;
    adapt5) args="--mtp $D --spec 5 --spec-adapt --draft-vocab $R" ;;
    adapt5c50) args="--mtp $D --spec 5 --spec-adapt --spec-cost 0.5 --draft-vocab $R" ;;
  esac
  step "B run $run: $arm (FLASHRT_WIN_FUSED8=$f8), forced, all corpora"
  f=$O/replay-$arm-r$run
  FLASHRT_WIN_FUSED8=$f8 timeout 3600 $MEM python3 $B/spec_replay.py $E $M $CORPORA --label $arm --out $f.jsonl --engine-log $f.err -- $args > $f.txt 2>&1
  rc=$?; echo "rc=$rc"; tail -6 $f.txt
  grep -E "expert cache" $f.err | head -1
  wait_vram
  [ $rc = 0 ] || { echo "run $run failed; stopping"; exit 1; }
  check_abort
done
python3 $B/spec_sum.py --base spec3 $O/replay-*-r*.jsonl > $O/spec-sum.txt 2>&1; echo "spec_sum rc=$?"
python3 $B/spec_sum.py --base spec3 --md $O/replay-*-r*.jsonl > $O/spec-sum.md 2>&1
cat $O/spec-sum.txt
echo "ALLDONE $(date +%T)"
