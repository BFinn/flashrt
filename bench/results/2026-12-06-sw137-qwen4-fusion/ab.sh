#!/bin/bash
# sw137 A/B step: hc test, decode speed (3 windows), KLD (decode path), profile
set -u
TAG=$1
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
FRQ=${FRQ:-$FLASHRT/build-qwen4}
OUT=$BENCH/sw137
cd $BENCH/sw134
[ "${NOTEST:-0}" = 1 ] || $FRQ/test_hc_decode > $OUT/test-hc-$TAG.log 2>&1; echo "test_hc rc=$? $(grep -c FAIL $OUT/test-hc-$TAG.log) FAIL"
$FRQ/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8 > $OUT/dec-$TAG.log 2>&1; echo "bench rc=$?"; grep -E "^decode" $OUT/dec-$TAG.log
[ "${NOKLD:-0}" = 1 ] || { $FRQ/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $OUT/kld-$TAG.log 2>&1; echo "kld rc=$?"; grep -iE "KLD|same top" $OUT/kld-$TAG.log | head -4; }
[ "${NOPROF:-0}" = 1 ] || { bash $OUT/prof.sh $TAG > /dev/null 2>&1; python3 $OUT/tok.py $OUT/trace-$TAG.csv sum | head -14; }
