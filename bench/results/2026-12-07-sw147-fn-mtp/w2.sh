#!/bin/bash
# sw147 window 2: k_gdn_fused for verify windows (T 2-4). Exactness (KLD decode and verify windows;
# MTP rounds and tokens with and without), then on/off in one process (fr_bench --exp-ab with
# FLASHRT_Q8V_QKV=0): Qwen4 MTP, Flash-Next MTP, Qwen4 plain
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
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
export FLASHRT_PLE_RAM=wait
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $O/kld-dec.log 2>&1; echo "decode: $(grep "KLD mean" $O/kld-dec.log)"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 --window 3 > $O/kld-win3.log 2>&1; echo "win3: $(grep "KLD mean" $O/kld-win3.log)"
for v in 1 0; do FLASHRT_GDN_FUSED=$v $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 --mtp $D --spec 2 --draft-vocab $R > $O/qmtp-tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/qmtp-tok1.log) <(grep "^tokens:" $O/qmtp-tok0.log) && echo "Qwen4 MTP tokens: same" || echo "Qwen4 MTP tokens: DIFFER"
echo "  on: $(spec $O/qmtp-tok1.log)"; echo "  off: $(spec $O/qmtp-tok0.log)"
unset FLASHRT_PLE_RAM
for v in 1 0; do FLASHRT_GDN_FUSED=$v $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 2 --kv q8 --mtp $FD --spec 2 --draft-vocab $R > $O/fmtp-tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/fmtp-tok1.log) <(grep "^tokens:" $O/fmtp-tok0.log) && echo "Flash-Next MTP tokens: same" || echo "Flash-Next MTP tokens: DIFFER"
echo "  on: $(spec $O/fmtp-tok1.log)"; echo "  off: $(spec $O/fmtp-tok0.log)"
check_abort
step "Qwen4 MTP spec 2 on/off (2 runs x 6 windows, each order)"
export FLASHRT_PLE_RAM=wait
for r in 1 2; do for sw in "" "--ab-swap"; do
  tag=qmtp-r$r${sw:+-swap}
  FLASHRT_Q8V_QKV=0 $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $D --spec 2 --draft-vocab $R --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done; done
step "Qwen4 plain on/off (8 windows, each order)"
for sw in "" "--ab-swap"; do
  tag=q-plain${sw:+-swap}
  FLASHRT_Q8V_QKV=0 $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done
unset FLASHRT_PLE_RAM
step "Flash-Next MTP spec 2 on/off (2 runs x 6 windows, each order)"
for r in 1 2; do for sw in "" "--ab-swap"; do
  tag=fmtp-r$r${sw:+-swap}
  FLASHRT_Q8V_QKV=0 $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $FD --spec 2 --draft-vocab $R --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done; done
echo ALLDONE $(date +%T)
