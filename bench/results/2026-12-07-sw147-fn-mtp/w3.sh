#!/bin/bash
# sw147 window 3: k_attn_part in two halves for windows (128 registers, two blocks an SM; G <= 8).
# Exactness (KLD verify windows, MTP rounds and tokens), then on/off in one process (fr_bench
# --exp-ab with FLASHRT_GDN_FUSED=0 FLASHRT_Q8V_QKV=0, so only this toggles), Qwen4 MTP
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
O=$BENCH/sw147; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=40 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
spec() { echo "$(grep -E "^speculative" $1 | grep -oE "[0-9]+ rounds, [0-9.]+ tokens per round"); $(grep -oE "accepted drafts.*" $1)"; }
step "exactness"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 --window 3 > $O/attn-kld-win3.log 2>&1; echo "win3: $(grep "KLD mean" $O/attn-kld-win3.log)"
for v in 1 0; do FLASHRT_ATTN_HALF=$v $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 --mtp $D --spec 2 --draft-vocab $R > $O/attn-tok$v.log 2>&1; check_abort; done
cmp -s <(grep "^tokens:" $O/attn-tok1.log) <(grep "^tokens:" $O/attn-tok0.log) && echo "MTP tokens: same" || echo "MTP tokens: DIFFER"
echo "  on: $(spec $O/attn-tok1.log)"; echo "  off: $(spec $O/attn-tok0.log)"
step "Qwen4 MTP spec 2 on/off (2 runs x 6 windows, each order)"
for r in 1 2; do for sw in "" "--ab-swap"; do
  tag=attn-r$r${sw:+-swap}
  FLASHRT_GDN_FUSED=0 FLASHRT_Q8V_QKV=0 $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $D --spec 2 --draft-vocab $R --exp-ab $sw > $O/ab-$tag.log 2>&1
  echo "$tag: $(arms $O/ab-$tag.log "experiment on" "experiment off")"; check_abort
done; done
echo ALLDONE $(date +%T)
