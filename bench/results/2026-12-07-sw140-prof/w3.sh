#!/bin/bash
# sw140 window 3: L2 prefetch of the hc mix weights ahead (FLASHRT_L2_AHEAD), on/off in one process
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
O=$BENCH/sw140; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=40 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "decode 2K, L2 ahead on/off (2 runs x 8 windows, each order)"
for r in 1 2; do for sw in "" "--ab-swap"; do
  tag=r$r${sw:+-swap}
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --pf-ab $sw > $O/pf-$tag.log 2>&1
  echo "$tag: $(arms $O/pf-$tag.log "L2 ahead on" "L2 ahead off")"; check_abort
done; done
step "MTP spec 2, L2 ahead on/off (6 windows, each order)"
for sw in "" "--ab-swap"; do
  tag=mtp${sw:+-swap}
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $D --spec 2 --draft-vocab $R --pf-ab $sw > $O/pf-$tag.log 2>&1
  echo "$tag: $(arms $O/pf-$tag.log "L2 ahead on" "L2 ahead off")"; check_abort
done
echo ALLDONE $(date +%T)
