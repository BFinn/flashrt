#!/bin/bash
# sw145 window 1: Flash-Next's decode step, nsys (64 tokens at 2K, PDL on)
set -u
source $FLASHRT/bench/p0/lib.sh
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw145; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NSYS=/usr/local/cuda-12.9/bin/nsys
NEED_RAM_GB=45 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
$NSYS profile -o $O/prof-fn --force-overwrite true --capture-range=cudaProfilerApi --cuda-graph-trace=node --trace=cuda \
  $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --kv q8 --gen 64 > $O/prof-fn.log 2>&1
$NSYS stats --force-export=true --report cuda_gpu_trace --format csv $O/prof-fn.nsys-rep > $O/trace-fn.csv 2>/dev/null
echo ALLDONE $(date +%T)
