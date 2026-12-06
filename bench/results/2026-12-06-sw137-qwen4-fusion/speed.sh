#!/bin/bash
# interleaved decode speed: base build vs the working build, N rounds; prints windows per arm
set -u
TAG=$1; N=${2:-2}
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
OUT=$BENCH/sw137
cd $BENCH/sw134
for r in $(seq 1 $N); do
  for arm in base $TAG; do
    B=$FLASHRT/build-qwen4; [ $arm = base ] && B=$HOME/src/flashrt-base/build
    $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 ${EXTRA:-} > $OUT/spd-$arm-$TAG-r$r.log 2>&1
    echo "$arm r$r: $(grep -oE "[0-9.]+ tok/s \(fast" $OUT/spd-$arm-$TAG-r$r.log | grep -oE "^[0-9.]+" | tr "\n" " ")"
  done
done
