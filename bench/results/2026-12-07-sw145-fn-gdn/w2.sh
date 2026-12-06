#!/bin/bash
# sw145 window 2: k_gdn_fused for Flash-Next (BF16 alpha / beta from linear_multi). Exactness (tokens,
# KLD), on/off in one process (fr_bench --exp-ab with FLASHRT_Q8V_QKV=0), plain and MTP spec 2; Qwen4 tokens
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
FD=$DATA/flashnext-gsq-q2_0/mtp-Flash-Next-Q8_0-noembd.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
O=$BENCH/sw145; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "exactness: Flash-Next tokens with and without, KLD (0.008510); Qwen4 tokens"
for v in 1 0; do FLASHRT_GDN_FUSED=$v $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 2 --kv q8 > $O/fn-tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/fn-tok1.log) <(grep "^tokens:" $O/fn-tok0.log) && echo "Flash-Next tokens: same" || echo "Flash-Next tokens: DIFFER"
$B/fr_kld $FN $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 > $O/fn-kld.log 2>&1; echo "Flash-Next: $(grep "KLD mean" $O/fn-kld.log)"
for v in 1 0; do FLASHRT_GDN_FUSED=$v FLASHRT_PLE_RAM=wait $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 2 --kv q8 > $O/q-tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/q-tok1.log) <(grep "^tokens:" $O/q-tok0.log) && echo "Qwen4 tokens: same" || echo "Qwen4 tokens: DIFFER"
step "Flash-Next decode on/off (2 runs x 6 windows, each order)"
for r in 1 2; do for sw in "" "--ab-swap"; do
  tag=fn-r$r${sw:+-swap}
  FLASHRT_Q8V_QKV=0 $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done; done
step "Flash-Next MTP spec 2 on/off (6 windows, each order)"
for sw in "" "--ab-swap"; do
  tag=fn-mtp${sw:+-swap}
  FLASHRT_Q8V_QKV=0 $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $FD --spec 2 --draft-vocab $R --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done
echo ALLDONE $(date +%T)
