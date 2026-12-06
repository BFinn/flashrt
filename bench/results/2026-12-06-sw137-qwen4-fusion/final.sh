#!/bin/bash
# sw137 final: base (5fdafda) vs new, interleaved; KLD paths; tests
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
O=$BENCH/sw137; cd $BENCH/sw134
NEW=$FLASHRT/build-qwen4; BASE=$HOME/src/flashrt-base/build
NEED_RAM_GB=40 take_gpu
tok() { grep -oE "[0-9.]+ tok/s \((fast|spec)" $1 | grep -oE "^[0-9.]+" | tr "\n" " "; }
step "decode 2K, 3 rounds"
for r in 1 2 3; do for arm in base new; do B=$NEW; [ $arm = base ] && B=$BASE
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > $O/f-2k-$arm-r$r.log 2>&1
  echo "2k $arm r$r: $(tok $O/f-2k-$arm-r$r.log)"; done; done
step "MTP spec 2 at 2K, 2 rounds"
for r in 1 2; do for arm in base new; do B=$NEW; [ $arm = base ] && B=$BASE
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 --mtp $D --spec 2 --draft-vocab $R > $O/f-mtp-$arm-r$r.log 2>&1
  echo "mtp $arm r$r: $(grep -oE "[0-9.]+ tok/s" $O/f-mtp-$arm-r$r.log | grep -v prefill | tail -3 | grep -oE "^[0-9.]+" | tr "\n" " ")"; done; done
step "decode at 32K, 2 rounds"
for r in 1 2; do for arm in base new; do B=$NEW; [ $arm = base ] && B=$BASE
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 32768 --prefill-chunk auto --gen 128 --windows 2 --kv q8 > $O/f-32k-$arm-r$r.log 2>&1
  echo "32k $arm r$r: $(tok $O/f-32k-$arm-r$r.log) | $(grep -oE "prefill: .*tok/s" $O/f-32k-$arm-r$r.log | head -1)"; done; done
step "KLD: verify windows (new), prefill path (base, new)"
$NEW/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 --window 3 > $O/f-kld-win3-new.log 2>&1; echo "win3 new: $(grep "KLD mean" $O/f-kld-win3-new.log)"
for arm in base new; do B=$NEW; [ $arm = base ] && B=$BASE
  $B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --kv q8 --prefill-chunk 8192 > $O/f-kld-prefill-$arm.log 2>&1; echo "prefill $arm: $(grep "KLD mean" $O/f-kld-prefill-$arm.log)"; done
