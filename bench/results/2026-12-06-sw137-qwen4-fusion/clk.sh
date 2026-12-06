#!/bin/bash
# decode runs with the GPU clocks sampled: bench, bench, short load, bench
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
OUT=$BENCH/sw137
cd $BENCH/sw134
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader -lms 250 > $OUT/clk.csv &
SMI=$!
for i in 1 2; do
  $FLASHRT/build-qwen4/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > $OUT/clk-b$i.log 2>&1
  echo "bench $i $(date +%T.%N | cut -c1-12): $(grep -oE "[0-9.]+ tok/s \(fast" $OUT/clk-b$i.log | grep -oE "^[0-9.]+" | tr "\n" " ")"
done
$FLASHRT/build-qwen4/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 1 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $OUT/clk-kld.log 2>&1
echo "kld done $(date +%T.%N | cut -c1-12)"
$FLASHRT/build-qwen4/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > $OUT/clk-b3.log 2>&1
echo "bench 3 $(date +%T.%N | cut -c1-12): $(grep -oE "[0-9.]+ tok/s \(fast" $OUT/clk-b3.log | grep -oE "^[0-9.]+" | tr "\n" " ")"
kill $SMI
