#!/bin/bash
# sw134b: the follow-up runs after sw134.sh, each in its own short window (lib.sh's take_gpu),
# at flashrt 713faed (the hc down_inject split and the prefill planes; sw134.sh itself ran at
# da1227d and stopped at load on blk.0.hc_attn_down.weight).
#   1. flashrt decode at 2K (fr-decode-2k.log; replaces sw134.sh's failed run).
#   2. flashrt KLD, decode path (--fast; the unscored half prefilled in chunks of 4,096, because
#      the reference MoE path is Q2_0-only) and prefill path (every scored logit from a chunk),
#      q8 KV; then the prefill path with f16 KV.
#   3. The noise floor: llama.cpp against its own base, with q8_0 KV (ubatch 512) and with
#      ubatch 16 (f16 KV).
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
FRQ=$FLASHRT/build-qwen4
LQ=$LLAMA_Q4/build/bin
C=$DATA/wikitext-2-raw/wiki.test.raw
cd $BENCH/sw134
NEED_RAM_GB=40 take_gpu

$FRQ/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > fr-decode-2k.log 2>&1
$FRQ/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > fr-kld-fast.log 2>&1
$FRQ/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --kv q8 --prefill-chunk 8192 > fr-kld-prefill.log 2>&1
$FRQ/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --kv f16 --prefill-chunk 8192 > fr-kld-prefill-f16.log 2>&1

COMMON=(-m $Q -f $C -c 8192 --chunks 2 --no-warmup -ngl 99 -ot "ffn_.*_exps=CPU" -fa on -t 12 --kl-divergence-base kl8k-f16.bin --kl-divergence)
LD_LIBRARY_PATH=$LQ $LQ/llama-perplexity "${COMMON[@]}" -b 512 -ub 512 -ctk q8_0 -ctv q8_0 > kl8k-llama-q8.log 2>&1
LD_LIBRARY_PATH=$LQ $LQ/llama-perplexity "${COMMON[@]}" -b 16 -ub 16 -ctk f16 -ctv f16 > kl8k-llama-ub16.log 2>&1
