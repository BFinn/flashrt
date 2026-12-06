#!/bin/bash
# Flash-Next regression: KLD (decode path) and decode speed, base build vs the working build
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
OUT=$BENCH/sw137
cd $BENCH/sw134
for arm in base new; do
  B=$FLASHRT/build-qwen4; [ $arm = base ] && B=$HOME/src/flashrt-base/build
  $B/fr_kld $FN $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 > $OUT/fn-kld-$arm.log 2>&1
  echo "$arm kld rc=$? $(grep -E "KLD mean" $OUT/fn-kld-$arm.log)"
done
for r in 1 2; do for arm in base new; do
  B=$FLASHRT/build-qwen4; [ $arm = base ] && B=$HOME/src/flashrt-base/build
  $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 2 --kv q8 > $OUT/fn-dec-$arm-r$r.log 2>&1
  echo "$arm r$r rc=$?: $(grep -oE "[0-9.]+ tok/s \(fast" $OUT/fn-dec-$arm-r$r.log | grep -oE "^[0-9.]+" | tr "\n" " ")"
done; done
