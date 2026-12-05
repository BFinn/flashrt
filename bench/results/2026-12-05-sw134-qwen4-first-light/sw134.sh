#!/bin/bash
# sw134: Qwen4-35B-A3B (Unsloth UD-IQ4_XS: IQ4_XS gate/up, Q4_K down experts) first light on the
# 16 GB box, and its llama.cpp baselines.
#   1. ctest on the qwen4-35b build, GPU tests included (FLASHRT_TEST_MODEL = Flash-Next's GGUF in
#      $FLASHNEXT_MODELS, so the Q2_0 paths are checked for regressions too).
#   2. fr_inspect on the Qwen4 GGUF.
#   3. llama.cpp (model: qwen4, #33626): the same-quant KLD base (2 x 8K wikitext, FP16 KV, experts
#      on the CPU), then llama-bench decode/prefill with as many layers' experts on the GPU as fit
#      (--n-cpu-moe), and all experts on the CPU.
#   4. flashrt: decode at 2K (fr_bench, q8 KV, 3 windows of 128), then the KLD gate (fr_kld --fast)
#      against step 3's base.
# take_gpu stops the live flashrt-server for the window and starts it again on exit.
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
FRQ=$FLASHRT/build-qwen4
LQ=$LLAMA_Q4/build/bin
C=$DATA/wikitext-2-raw/wiki.test.raw
O=$BENCH/sw134
mkdir -p $O
cd $O
echo "flashrt $(git -C $FLASHRT rev-parse --short HEAD)$(git -C $FLASHRT diff --quiet || echo ' (uncommitted changes)'); llama.cpp $(git -C $LLAMA_Q4 rev-parse --short HEAD)"

step "prompt ids (llama.cpp's tokenizer for this GGUF)"
[ -s wiki.ids.txt ] || $LQ/llama-tokenize -m $Q -f $C --ids --log-disable 2>/dev/null | tr -d '[],' > wiki.ids.txt
echo "$(wc -w < wiki.ids.txt) ids"

NEED_RAM_GB=45 take_gpu

step ctest
(cd $FRQ && FLASHRT_TEST_MODEL=$FLASHNEXT_MODELS/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf ctest --output-on-failure) > ctest.log 2>&1
tail -3 ctest.log

step fr_inspect
$FRQ/fr_inspect $Q --vram-mib 16303 --overhead-mib 900 --mtp-mib 0 --kv-resident 4096 > inspect.log 2>&1
cat inspect.log

step "llama.cpp KLD base (FP16 KV, experts on the CPU)"
LD_LIBRARY_PATH=$LQ $LQ/llama-perplexity -m $Q -f $C -c 8192 --chunks 2 --no-warmup -ngl 99 -ot "ffn_.*_exps=CPU" -fa on -t 12 \
  -b 512 -ub 512 -ctk f16 -ctv f16 --kl-divergence-base kl8k-f16.bin > kl8k-base.log 2>&1
grep -E "Final estimate|error|failed" kl8k-base.log | tail -3

step "llama.cpp llama-bench"
for N in 8 10 12; do
  LD_LIBRARY_PATH=$LQ timeout 900 $LQ/llama-bench -m $Q -ngl 99 --n-cpu-moe $N -fa 1 -t 12 -p 2048 -n 128 -r 3 -o md \
    > bench-ncmoe$N.md 2> bench-ncmoe$N.err
  echo "n-cpu-moe $N rc=$?"; cat bench-ncmoe$N.md | tail -3
done
LD_LIBRARY_PATH=$LQ timeout 900 $LQ/llama-bench -m $Q -ngl 99 -ot "ffn_.*_exps=CPU" -fa 1 -t 12 -p 2048 -n 128 -r 3 -o md \
  > bench-cpu-experts.md 2> bench-cpu-experts.err
echo "experts on CPU rc=$?"; tail -3 bench-cpu-experts.md

step "flashrt decode at 2K"
wait_vram
timeout 1200 $FRQ/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > fr-decode-2k.log 2>&1
echo "rc=$?"; tail -25 fr-decode-2k.log

step "flashrt KLD gate"
wait_vram
timeout 1800 $FRQ/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 > fr-kld.log 2>&1
echo "rc=$?"; tail -15 fr-kld.log
echo ALLDONE
