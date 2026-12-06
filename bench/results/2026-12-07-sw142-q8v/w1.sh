#!/bin/bash
# sw142 window 1: the one-token Q8_0 mat-vec (weights loaded before the dependent launch's wait,
# FLASHRT_Q8V) and the QSA q, k, v in one launch (FLASHRT_Q8V_QKV): exactness, then on/off in one
# process (fr_bench --exp-ab), each part alone and both, both orders
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
O=$BENCH/sw142; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=40 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "exactness: the same 3 x 128 tokens with both parts and without"
for v in 1 0; do FLASHRT_Q8V=$v FLASHRT_Q8V_QKV=$v $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > $O/tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/tok1.log) <(grep "^tokens:" $O/tok0.log) && echo "tokens: same" || echo "tokens: DIFFER"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $O/kld-dec.log 2>&1; echo "KLD decode: $(grep "KLD mean" $O/kld-dec.log)"
check_abort
step "decode 2K on/off in one process: both parts; the Q8_0 kernel alone; q, k, v in one launch alone (2 runs x 8 windows, each order)"
for arm in both q8v qkv; do
  case $arm in both) e="";; q8v) e="FLASHRT_Q8V_QKV=0";; qkv) e="FLASHRT_Q8V=0";; esac
  for r in 1 2; do for sw in "" "--ab-swap"; do
    tag=$arm-r$r${sw:+-swap}
    env $e $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --exp-ab $sw > $O/ab-$tag.log 2>&1
    echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
  done; done
done
step "MTP spec 2, both parts on/off (6 windows, each order)"
for sw in "" "--ab-swap"; do
  tag=mtp${sw:+-swap}
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $D --spec 2 --draft-vocab $R --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done
echo ALLDONE $(date +%T)
