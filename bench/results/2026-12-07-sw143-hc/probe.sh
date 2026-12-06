#!/bin/bash
# sw143 window 1: how much of the hc mix's time is its weight reads. nsys (64 tokens at 2K) with the
# real weights and with every layer on layer 0's (FLASHRT_HC_PROBE=1: they stay in L2; outputs wrong)
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw143; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NSYS=/usr/local/cuda-12.9/bin/nsys
NEED_RAM_GB=40 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
for p in 0 1; do
  step "probe $p"
  FLASHRT_HC_PROBE=$p $NSYS profile -o $O/prof-p$p --force-overwrite true --capture-range=cudaProfilerApi --cuda-graph-trace=node --trace=cuda \
    $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --kv q8 --gen 64 > $O/prof-p$p.log 2>&1
  $NSYS stats --force-export=true --report cuda_gpu_trace --format csv $O/prof-p$p.nsys-rep > $O/trace-p$p.csv 2>/dev/null
  python3 $FLASHRT/bench/results/2026-12-07-sw140-prof/ksum.py $O/trace-p$p.csv 64 12 > $O/sum-p$p.txt; head -14 $O/sum-p$p.txt
  check_abort
done
echo ALLDONE $(date +%T)
