#!/bin/bash
# sw147 window 5, the build as committed: every exp_arm path together (sw142 q, k, v; sw143/147
# fused GDN incl. windows; sw147 attention halves and 2 x 6) on against off in one process; the
# KLD of Flash-Next's verify windows with and without the 2 x 6 split; then the checks
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
FD=$DATA/flashnext-gsq-q2_0/mtp-Flash-Next-Q8_0-noembd.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
O=$BENCH/sw147/f; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "Flash-Next verify-window KLD with and without the 2 x 6 split; Qwen4 KLD"
for v in 1 0; do FLASHRT_ATTN_SPLIT12=$v $B/fr_kld $FN $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --window 3 > $O/fn-kld-win3-s$v.log 2>&1; echo "split $v: $(grep "KLD mean" $O/fn-kld-win3-s$v.log)"; done
FLASHRT_PLE_RAM=wait $B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $O/kld-dec.log 2>&1; echo "Qwen4 decode: $(grep "KLD mean" $O/kld-dec.log)"
FLASHRT_PLE_RAM=wait $B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 --window 3 > $O/kld-win3.log 2>&1; echo "Qwen4 win3: $(grep "KLD mean" $O/kld-win3.log)"
check_abort
step "all on / all off in one process (each order)"
for m in q-plain q-mtp fn-plain fn-mtp; do for sw in "" "--ab-swap"; do
  case $m in
    q-plain) a="$Q --windows 8"; e="FLASHRT_PLE_RAM=wait";;
    q-mtp) a="$Q --windows 6 --mtp $D --spec 2 --draft-vocab $R"; e="FLASHRT_PLE_RAM=wait";;
    fn-plain) a="$FN --windows 6"; e="FLASHRT_X=1";;
    fn-mtp) a="$FN --windows 6 --mtp $FD --spec 2 --draft-vocab $R"; e="FLASHRT_X=1";;
  esac
  tag=$m${sw:+-swap}
  env $e $B/fr_bench $a --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --kv q8 --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done; done
echo ALLDONE $(date +%T)
