#!/bin/bash
# sw147 window 4: Flash-Next's attention (12 query heads per KV head) as 2 blocks of 6, in halves
# (FLASHRT_ATTN_SPLIT12). Exactness (KLD, MTP rounds and tokens), then on/off in one process
# (fr_bench --exp-ab with the other experiments off), plain and MTP spec 2
set -u
source $FLASHRT/bench/p0/lib.sh
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
FD=$DATA/flashnext-gsq-q2_0/mtp-Flash-Next-Q8_0-noembd.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
O=$BENCH/sw147; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
spec() { echo "$(grep -E "^speculative" $1 | grep -oE "[0-9]+ rounds, [0-9.]+ tokens per round"); $(grep -oE "accepted drafts.*" $1)"; }
step "exactness"
$B/fr_kld $FN $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 > $O/s12-fn-kld.log 2>&1; echo "Flash-Next: $(grep "KLD mean" $O/s12-fn-kld.log)"
$B/fr_kld $FN $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --window 3 > $O/s12-fn-kld-win3.log 2>&1; echo "Flash-Next win3: $(grep "KLD mean" $O/s12-fn-kld-win3.log)"
for v in 1 0; do FLASHRT_ATTN_SPLIT12=$v $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 2 --kv q8 --mtp $FD --spec 2 --draft-vocab $R > $O/s12-tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/s12-tok1.log) <(grep "^tokens:" $O/s12-tok0.log) && echo "MTP tokens: same" || echo "MTP tokens: DIFFER"
echo "  on: $(spec $O/s12-tok1.log)"; echo "  off: $(spec $O/s12-tok0.log)"
export FLASHRT_GDN_FUSED=0 FLASHRT_Q8V_QKV=0 FLASHRT_ATTN_HALF=0
step "Flash-Next plain on/off (6 windows, each order)"
for sw in "" "--ab-swap"; do
  tag=s12-plain${sw:+-swap}
  $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done
step "Flash-Next MTP spec 2 on/off (2 runs x 6 windows, each order)"
for r in 1 2; do for sw in "" "--ab-swap"; do
  tag=s12-mtp-r$r${sw:+-swap}
  $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $FD --spec 2 --draft-vocab $R --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done; done
echo ALLDONE $(date +%T)
