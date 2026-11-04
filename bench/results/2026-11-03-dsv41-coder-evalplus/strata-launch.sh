#!/bin/sh
# Build Strata v0.2.10's DeepSeek engine against CUDA 12.9 (the prebuilt one needs a CUDA 13 driver; the box has 575),
# then serve the Coder from its GGUF shards. Shard 6 of IQ2_XXS is a symlink to the Engram IQ4_NL file; all files on NVMe.
set -eu
cd "$STRATA"   # checkout of tag v0.2.10 (ffa80d7)
cmake -B build-dsv41 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.9
cmake --build build-dsv41 --target strata-dsv41
STRATA_DSV41_EXE=$STRATA/build-dsv41/strata-dsv41 strata launch --family deepseek41 --model ista-das-coder \
  --model-path "$MODELS/deepseek-v41-flash-1017-coder/IQ2_XXS" --context 16k --vision off --speed full --tune skip \
  --access local --port 8080 --no-tui --yes
