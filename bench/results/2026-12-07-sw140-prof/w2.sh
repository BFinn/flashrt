#!/bin/bash
# sw140 window 2: (1) host time in cudaGraphLaunch without a profiler; (2) nsys at graph level
# (node-level tracing slows graph launches); (3) fr_bench MTP before and after the set_vocab fix.
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
O=$BENCH/sw140; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NSYS=/usr/local/cuda-12.9/bin/nsys
NEED_RAM_GB=40 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
step "plain decode 2K, 8 windows: tok/s and host time in cudaGraphLaunch (pre + post)"
for r in 1 2; do
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 > $O/launch-r$r.log 2>&1
  grep -oE "[0-9.]+ tok/s.*graph launch [0-9. +]+us" $O/launch-r$r.log | sed -E 's/\(fast.*hit rate [0-9.]+%, swaps [0-9]+//' ; check_abort
done
step "nsys, graph-level trace: the GPU's idle time between the pre and post graphs"
$NSYS profile -o $O/prof-graph --force-overwrite true --capture-range=cudaProfilerApi --cuda-graph-trace=graph --trace=cuda \
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --kv q8 --gen 64 > $O/prof-graph.log 2>&1
$NSYS stats --force-export=true --report cuda_gpu_trace --format csv $O/prof-graph.nsys-rep > $O/trace-graph.csv 2>/dev/null
echo "graph-level: $(grep -oE "[0-9.]+ tok/s.*us" $O/prof-graph.log)"; check_abort
step "MTP spec 2, base (draft head: full vocabulary in fr_bench) against the fix, alternating (3 rounds x 6 windows)"
for r in 1 2 3; do
  for arm in base new; do
    bin=$B/fr_bench; [ $arm = base ] && bin=$O/fr_bench.base
    $bin $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $D --spec 2 --draft-vocab $R > $O/mtp-$arm-r$r.log 2>&1
    echo "$arm r$r: $(grep -oE "[0-9.]+ tok/s \(spec" $O/mtp-$arm-r$r.log | grep -oE "^[0-9.]+" | tr '\n' ' ')| $(grep -iE "accept|drafts kept" $O/mtp-$arm-r$r.log | head -1)"
    check_abort
  done
  cmp -s <(grep "^tokens:" $O/mtp-base-r$r.log) <(grep "^tokens:" $O/mtp-new-r$r.log) && echo "r$r tokens: same" || echo "r$r tokens: DIFFER"
done
echo ALLDONE $(date +%T)
