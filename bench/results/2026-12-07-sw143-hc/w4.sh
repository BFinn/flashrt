#!/bin/bash
# sw142 window 4, the build as it will be committed: the GDN conv + delta rule in one launch at decode
# (FLASHRT_GDN_FUSED; --exp-ab with FLASHRT_Q8V_QKV=0). Exactness (tokens, KLD), on/off in one process at 2K, 32K and MTP; Flash-Next.
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw143/f; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "exactness: tokens with and without; KLD decode path and verify windows (sw137-sw140: 0.016944)"
for v in 1 0; do FLASHRT_GDN_FUSED=$v $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > $O/tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/tok1.log) <(grep "^tokens:" $O/tok0.log) && echo "tokens: same" || echo "tokens: DIFFER"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $O/kld-dec.log 2>&1; echo "decode: $(grep "KLD mean" $O/kld-dec.log)"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 --window 3 > $O/kld-win3.log 2>&1; echo "win3: $(grep "KLD mean" $O/kld-win3.log)"
check_abort
step "decode 2K on/off (3 runs x 8 windows, each order)"
for r in 1 2 3; do for sw in "" "--ab-swap"; do
  tag=r$r${sw:+-swap}
  FLASHRT_Q8V_QKV=0 $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done; done
step "32K on/off (4 windows, each order)"
for sw in "" "--ab-swap"; do
  tag=32k${sw:+-swap}
  FLASHRT_Q8V_QKV=0 $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 32768 --prefill-chunk auto --gen 128 --windows 4 --kv q8 --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off") | $(grep -oE "prefill: .*tok/s" $O/ab-$tag.log | head -1)"; check_abort
done
step "MTP spec 2 on/off (6 windows, each order)"
for sw in "" "--ab-swap"; do
  tag=mtp${sw:+-swap}
  FLASHRT_Q8V_QKV=0 $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $D --spec 2 --draft-vocab $R --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done
step "Flash-Next: tokens with and without, KLD (sw137-sw140: 0.008510), on/off (6 windows, each order)"
for v in 1 0; do FLASHRT_GDN_FUSED=$v $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 2 --kv q8 > $O/fn-tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/fn-tok1.log) <(grep "^tokens:" $O/fn-tok0.log) && echo "tokens: same" || echo "tokens: DIFFER"
$B/fr_kld $FN $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 > $O/fn-kld.log 2>&1; echo "Flash-Next: $(grep "KLD mean" $O/fn-kld.log)"
for sw in "" "--ab-swap"; do
  tag=fn${sw:+-swap}
  FLASHRT_Q8V_QKV=0 $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done
echo ALLDONE $(date +%T)
