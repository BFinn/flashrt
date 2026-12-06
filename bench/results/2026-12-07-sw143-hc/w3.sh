#!/bin/bash
# sw143 window 3: GDN conv + alpha/beta + delta rule + gated norm in one launch at one-token decode
# (k_gdn_fused, FLASHRT_GDN_FUSED). Exactness (tokens, KLD) first, then on/off in one process
# (fr_bench --exp-ab with FLASHRT_Q8V_QKV=0 so only this toggles), Flash-Next too.
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw143; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "exactness: tokens with and without; KLD decode path (0.016944)"
for v in 1 0; do FLASHRT_GDN_FUSED=$v $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > $O/gf-tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/gf-tok1.log) <(grep "^tokens:" $O/gf-tok0.log) && echo "tokens: same" || { echo "tokens: DIFFER"; diff <(grep "^tokens:" $O/gf-tok1.log | tr ' ' '\n') <(grep "^tokens:" $O/gf-tok0.log | tr ' ' '\n') | head -5; }
grep -E "tok/s" $O/gf-tok1.log | head -3
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $O/gf-kld-dec.log 2>&1; echo "decode: $(grep "KLD mean" $O/gf-kld-dec.log)"
check_abort
step "decode 2K on/off (2 runs x 8 windows, each order)"
for r in 1 2; do for sw in "" "--ab-swap"; do
  tag=gf-r$r${sw:+-swap}
  FLASHRT_Q8V_QKV=0 $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done; done
step "Flash-Next: tokens with and without"
for v in 1 0; do FLASHRT_GDN_FUSED=$v $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 2 --kv q8 > $O/gf-fn-tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/gf-fn-tok1.log) <(grep "^tokens:" $O/gf-fn-tok0.log) && echo "tokens: same" || echo "tokens: DIFFER"
echo ALLDONE $(date +%T)
