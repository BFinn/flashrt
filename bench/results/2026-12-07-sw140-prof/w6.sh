#!/bin/bash
# sw140 window 6: the GDN decode's qkv and gate z in one product of the fused attn_qkv_gate
# (FLASHRT_QKVZ), on/off in one process (fr_bench --exp-ab), both orders; exactness by KLD
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw140; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=40 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "decode 2K, one qkv+z product on/off (3 runs x 8 windows, each order)"
for r in 1 2 3; do for sw in "" "--ab-swap"; do
  tag=r$r${sw:+-swap}
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --exp-ab $sw > $O/qkvz-$tag.log 2>&1
  echo "$tag: $(arms $O/qkvz-$tag.log "experiment on" "experiment off")"; check_abort
done; done
step "32K, on/off (4 windows, each order)"
for sw in "" "--ab-swap"; do
  tag=32k${sw:+-swap}
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 32768 --prefill-chunk auto --gen 128 --windows 4 --kv q8 --exp-ab $sw > $O/qkvz-$tag.log 2>&1
  echo "$tag: $(arms $O/qkvz-$tag.log "experiment on" "experiment off")"; check_abort
done
step "exactness: the same 3 x 128 tokens with and without (separate processes)"
for v in 1 0; do FLASHRT_QKVZ=$v $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > $O/qkvz-tok$v.log 2>&1; done
cmp -s <(grep "^tokens:" $O/qkvz-tok1.log) <(grep "^tokens:" $O/qkvz-tok0.log) && echo "tokens: same ($(grep -c "^tokens:" $O/qkvz-tok1.log) lines)" || echo "tokens: DIFFER"
step "exactness: KLD decode path (sw139: 0.016944)"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $O/qkvz-kld-dec.log 2>&1; echo "decode: $(grep "KLD mean" $O/qkvz-kld-dec.log)"
echo ALLDONE $(date +%T)
