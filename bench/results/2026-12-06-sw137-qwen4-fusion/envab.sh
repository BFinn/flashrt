#!/bin/bash
# interleaved decode A/B over env settings on the working build: envab.sh TAG ROUNDS "name=ENV=..;ENV2=.." ...
set -u
TAG=$1; N=$2; shift 2
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
OUT=$BENCH/sw137
cd $BENCH/sw134
for r in $(seq 1 $N); do
  for arm in "$@"; do
    name=${arm%%=*}; envs=${arm#*=}
    B=$FLASHRT/build-qwen4; [ "$name" = base ] && B=$HOME/src/flashrt-base/build
    env $(echo "$envs" | tr ";" " ") $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 ${EXTRA:-} > $OUT/ab-$TAG-$name-r$r.log 2>&1
    echo "$name r$r: $(grep -oE "[0-9.]+ tok/s \(fast" $OUT/ab-$TAG-$name-r$r.log | grep -oE "^[0-9.]+" | tr "\n" " ")"
  done
done
