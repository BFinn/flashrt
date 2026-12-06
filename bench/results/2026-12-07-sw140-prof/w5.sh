#!/bin/bash
# sw140 window 5: rows per warp in the MoE decode kernels (moe_ggml k_gate_up_sh / k_down_sh), against
# one row per warp (sw139), in one process; exactness by KLD and tokens
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
O=$BENCH/sw140; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=40 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "decode 2K: rows per warp (gate GR, down DR) on/off in one process, 8 windows"
for v in "1 4" "1 2" "2 4"; do set -- $v
  for sw in "" "--ab-swap"; do
    tag=g$1d$2${sw:+-swap}
    FLASHRT_MOE_GR=$1 FLASHRT_MOE_DR=$2 $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --moe-ab $sw > $O/moe-$tag.log 2>&1
    echo "$tag: $(arms $O/moe-$tag.log "MoE rows on" "MoE rows off")"; check_abort
  done
done
step "MTP spec 2 (verify windows: T = 3), GR 1 DR 4 on/off, each order"
for sw in "" "--ab-swap"; do
  tag=mtp${sw:+-swap}
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $D --spec 2 --draft-vocab $R --moe-ab $sw > $O/moe-$tag.log 2>&1
  echo "$tag: $(arms $O/moe-$tag.log "MoE rows on" "MoE rows off")"; check_abort
done
step "exactness: KLD decode path and verify windows, GR 1 DR 4 (sw139: 0.016944 both)"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $O/kld-dec.log 2>&1; echo "decode: $(grep "KLD mean" $O/kld-dec.log)"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 --window 3 > $O/kld-win3.log 2>&1; echo "win3: $(grep "KLD mean" $O/kld-win3.log)"
echo ALLDONE $(date +%T)
