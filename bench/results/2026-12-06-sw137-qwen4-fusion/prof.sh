#!/bin/bash
# sw137 baseline profile: 64 decode tokens at 2K, no MTP, current build
set -u
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
TAG=${1:-base}
FRQ=${FRQ:-$FLASHRT/build-qwen4}
OUT=$BENCH/sw137
/usr/local/cuda-12.9/bin/nsys profile -o $OUT/prof-$TAG --force-overwrite true --capture-range=cudaProfilerApi --cuda-graph-trace=node --trace=cuda \
  $FRQ/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 64 --kv q8 > $OUT/prof-$TAG.log 2>&1
/usr/local/cuda-12.9/bin/nsys stats --report cuda_gpu_kern_sum --format csv $OUT/prof-$TAG.nsys-rep > $OUT/kern-$TAG.csv 2>/dev/null
/usr/local/cuda-12.9/bin/nsys stats --force-export=true --report cuda_gpu_trace --format csv $OUT/prof-$TAG.nsys-rep > $OUT/trace-$TAG.csv 2>/dev/null
echo done $TAG
