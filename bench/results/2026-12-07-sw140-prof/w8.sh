#!/bin/bash
# sw140 window 8: Flash-Next with the merged GDN qkv + gate product: tokens with and without, KLD
# (sw139: 0.008510), decode on/off in one process
set -u
source $FLASHRT/bench/p0/lib.sh
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw140; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "Flash-Next: the same tokens with and without"
for v in 1 0; do FLASHRT_QKVZ=$v $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 2 --kv q8 > $O/fn-tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/fn-tok1.log) <(grep "^tokens:" $O/fn-tok0.log) && echo "tokens: same" || echo "tokens: DIFFER"
step "Flash-Next decode, on/off in one process (6 windows, each order)"
for sw in "" "--ab-swap"; do
  tag=fn${sw:+-swap}
  $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --exp-ab $sw > $O/qkvz-$tag.log 2>&1
  echo "$tag: $(arms $O/qkvz-$tag.log "experiment on" "experiment off")"; check_abort
done
step "Flash-Next KLD"
$B/fr_kld $FN $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 > $O/fn-kld.log 2>&1; echo "Flash-Next: $(grep "KLD mean" $O/fn-kld.log)"
echo ALLDONE $(date +%T)
