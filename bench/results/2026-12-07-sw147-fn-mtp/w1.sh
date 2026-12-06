#!/bin/bash
# sw147 window 1: where a Flash-Next MTP spec 2 round goes (nsys, 64 tokens at 2K), and PCIe
# zero-copy misses again on today's build (--pcie-frac, alternating processes)
set -u
source $FLASHRT/bench/p0/lib.sh
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
FD=$DATA/flashnext-gsq-q2_0/mtp-Flash-Next-Q8_0-noembd.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
O=$BENCH/sw147; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NSYS=/usr/local/cuda-12.9/bin/nsys
NEED_RAM_GB=45 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
step "nsys, Flash-Next MTP spec 2"
$NSYS profile -o $O/prof-fnmtp --force-overwrite true --capture-range=cudaProfilerApi --cuda-graph-trace=node --trace=cuda \
  $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --kv q8 --gen 64 --mtp $FD --spec 2 --draft-vocab $R > $O/prof-fnmtp.log 2>&1
$NSYS stats --force-export=true --report cuda_gpu_trace --format csv $O/prof-fnmtp.nsys-rep > $O/trace-fnmtp.csv 2>/dev/null
grep -E "decode:|speculative|hit rate|host per token" $O/prof-fnmtp.log | head -5
check_abort
step "MTP spec 2, --pcie-frac 0 / 0.35 / 0.5, alternating processes (2 rounds x 4 windows)"
for r in 1 2; do for f in 0 0.35 0.5; do
  $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 4 --kv q8 --mtp $FD --spec 2 --draft-vocab $R --pcie-frac $f > $O/pcie-$f-r$r.log 2>&1
  echo "pcie $f r$r: $(grep -oE "[0-9.]+ tok/s \(spec" $O/pcie-$f-r$r.log | grep -oE "^[0-9.]+" | tr '\n' ' ')| $(grep -oE "expert cache hit rate.*" $O/pcie-$f-r$r.log)"
  check_abort
done; done
echo ALLDONE $(date +%T)
