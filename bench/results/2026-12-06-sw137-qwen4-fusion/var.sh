#!/bin/bash
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
cd $BENCH/sw134
for i in 1 2 3 4 5; do
  FLASHRT_PLE_STATS=1 $FLASHRT/build-qwen4/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > $BENCH/sw137/var-$i.log 2>&1
  echo "run $i: $(grep -oE "[0-9.]+ tok/s \(fast" $BENCH/sw137/var-$i.log | grep -oE "^[0-9.]+" | tr "\n" " ") | $(grep -oE "rows ready [0-9.]+" $BENCH/sw137/var-$i.log | tail -1)"
done
