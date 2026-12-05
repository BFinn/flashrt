#!/bin/bash
# sw135: the decode runs of 2026-12-05 after sw134, as run (each was its own short window; the
# flashrt commit per arm is in the README). Same inputs as sw134.
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
FRQ=$FLASHRT/build-qwen4
B=(--ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8)
K=(kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096)
cd $BENCH/sw134
NEED_RAM_GB=40 take_gpu

# MTP: drafts per round, head expert bits
$FRQ/fr_bench $Q "${B[@]}" --mtp $D --spec 2 --mtp-bits 2 --draft-vocab $R > fr-mtp2-2k.log 2>&1
for S in 3 4; do $FRQ/fr_bench $Q "${B[@]}" --mtp $D --spec $S --mtp-bits 2 --draft-vocab $R > fr-mtp$S-2k.log 2>&1; done
for MB in 4 8; do $FRQ/fr_bench $Q "${B[@]}" --mtp $D --spec 2 --mtp-bits $MB --draft-vocab $R > fr-mtp2-b$MB-2k.log 2>&1; done

# profile
/usr/local/cuda-12.9/bin/nsys profile -o prof --force-overwrite true --capture-range=cudaProfilerApi --cuda-graph-trace=node --trace=cuda \
  $FRQ/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 64 --kv q8 > prof.log 2>&1
/usr/local/cuda-12.9/bin/nsys stats --report cuda_gpu_kern_sum --format csv prof.nsys-rep > kern.csv

# hc arms. The converted-at-load arms (FLASHRT_HC_CONVERT, FLASHRT_HC_UP=bf16, inject-only) ran on
# uncommitted working trees between 713faed and af3a96a; that code was rejected and is not in the
# tree, so only the native fused arm reruns as written. The noconv row is the generic path, as at
# 713faed (FLASHRT_HC_CONVERT=0 in that build).
$FRQ/fr_bench $Q "${B[@]}" > fr-decode-2k-hcn2.log 2>&1
$FRQ/fr_kld $Q "${K[@]}" > fr-kld-fast-hcn2.log 2>&1
FLASHRT_HC_CONVERT=0 $FRQ/fr_kld $Q "${K[@]}" > fr-kld-fast-noconv.log 2>&1

# MTP on the native fused hc; verify windows
$FRQ/fr_bench $Q "${B[@]}" --mtp $D --spec 2 --draft-vocab $R > fr-mtp2-2k-af3.log 2>&1
$FRQ/fr_kld $Q "${K[@]}" --window 3 > fr-kld-win3.log 2>&1
