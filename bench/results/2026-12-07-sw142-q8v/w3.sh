#!/bin/bash
# sw142 window 3: the Q8_0 kernel launched plainly, on/off in one process (each part and both)
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw142; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=40 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "decode 2K on/off, plain launches of the Q8_0 kernel (FLASHRT_PDL_MASK without 32) (8 windows, each order)"
for arm in q8v; do
  case $arm in both) e="";; q8v) e="FLASHRT_Q8V_QKV=0";; qkv) e="FLASHRT_Q8V=0";; esac
  for sw in "" "--ab-swap"; do
    tag=np-$arm${sw:+-swap}
    env $e FLASHRT_PDL_MASK=0xffffffdf $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --exp-ab $sw > $O/ab-$tag.log 2>&1
    echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
  done
done
echo ALLDONE $(date +%T)
