#!/bin/bash
# sw140: where a decode token's time goes after sw139 (PDL), plain decode and MTP spec 2.
# nsys timeline (no counters: profiling is admin-only on <host>), 64 tokens at 2K.
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=${B:-$FLASHRT/build-qwen4}
O=$BENCH/sw140; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NSYS=/usr/local/cuda-12.9/bin/nsys
NEED_RAM_GB=40 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
prof() {  # prof <tag> <fr_bench args...>
  local t=$1; shift
  $NSYS profile -o $O/prof-$t --force-overwrite true --capture-range=cudaProfilerApi --cuda-graph-trace=node --trace=cuda \
    $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --kv q8 "$@" > $O/prof-$t.log 2>&1
  $NSYS stats --force-export=true --report cuda_gpu_trace --format csv $O/prof-$t.nsys-rep > $O/trace-$t.csv 2>/dev/null
  echo "$t: $(grep -oE "[0-9.]+ tok/s" $O/prof-$t.log | tr '\n' ' ')"; check_abort
}
step "plain decode, 64 tokens"; prof plain --gen 64
step "MTP spec 2, 64 tokens"; prof mtp --gen 64 --mtp $D --spec 2 --draft-vocab $R
step "plain, PDL off (gap reference)"; FLASHRT_PDL=0 prof plain-nopdl --gen 64
echo ALLDONE $(date +%T)
