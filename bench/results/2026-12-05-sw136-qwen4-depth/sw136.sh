#!/bin/bash
# sw136: Qwen4-35B-A3B (UD-IQ4_XS) at depth, and prefill. One window (lib.sh's take_gpu).
#  1. Server check on this model: flashrt-server (built into its own target dir, so the deployed
#     binary is untouched) + flashrt-engine as a temporary unit, bench/server_smoke.py against it.
#  2. Cold prefill: fr_bench over 2K / 8K / 32K / 128K / 245K wikitext ids (prefill tok/s of the
#     whole prompt, then a short decode at that depth).
#  3. llama.cpp prefill: llama-bench pp2048 / pp8192 at -ncmoe 10 (sw134's best fit), ub 512 and 2048.
#  4. Window 9's protocol (sw128): bench/reference/w9-ids.json (= $BENCH/strata-ids.json; Qwen4's
#     token list, merges and pre-tokenizer regex equal Flash-Next's, sw134, so these are its ids),
#     one growing conversation 1K / 32K / 134K / 250K, 384 tokens per depth, prefill of the new
#     tokens per turn. P no head, G MTP spec 2, greedy; 3 runs each, interleaved.
set -u
source $FLASHRT/bench/p0/lib.sh
M=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
V=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
LQ=$LLAMA_Q4/build/bin
O=$BENCH/sw136; mkdir -p $O; cd $O

step "server build"
CARGO_TARGET_DIR=$B/server-target nice cargo build --release --manifest-path $FLASHRT/server/Cargo.toml > server-build.log 2>&1
echo "cargo rc=$?"; SV=$B/server-target/release/flashrt-server

NEED_RAM_GB=40 take_gpu

step "server smoke"
systemd-run --user --unit=fr-server-sw136 --collect -p MemoryMax=56G bash -c "$SV --model $M --port 8090 --engine $B/flashrt-engine \
  --engine-arg $M --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 --engine-arg --draft-vocab --engine-arg $V \
  --engine-arg --ctx --engine-arg 65536 > $O/server.log 2>&1"
ok=0
for i in $(seq 450); do
  if curl -sf http://127.0.0.1:8090/v1/models > /dev/null; then ok=1; break; fi
  sleep 2
done
echo "server ready=$ok after $((i * 2)) s"
[ $ok = 1 ] && timeout 1200 python3 $FLASHRT/bench/server_smoke.py --url http://127.0.0.1:8090 > $O/smoke.txt 2>&1; echo "smoke rc=$?"
tail -3 $O/smoke.txt
systemctl --user stop fr-server-sw136
wait_vram

step "cold prefill (fr_bench)"
for N in 2048 8192 32768 131072 245760; do
  timeout 1500 $B/fr_bench $M --ids $BENCH/sw134/wiki.ids.txt --n-prompt $N --prefill-chunk auto --gen 128 --kv q8 > $O/fr-cold-$N.log 2>&1
  echo "n-prompt $N rc=$?"; grep -iE "prefill|decode:" $O/fr-cold-$N.log | tail -3
  wait_vram
done

step "llama.cpp prefill"
for UB in 512 2048; do
  LD_LIBRARY_PATH=$LQ timeout 1200 $LQ/llama-bench -m $M -ngl 99 --n-cpu-moe 10 -fa 1 -t 12 -p 2048,8192 -n 0 -ub $UB -r 3 -o md \
    > $O/llama-pp-ub$UB.md 2> $O/llama-pp-ub$UB.err
  echo "ub $UB rc=$?"; tail -3 $O/llama-pp-ub$UB.md
  wait_vram
done

step "window 9"
DB="python3 $FLASHRT/bench/flashrt_depthbench.py --engine $B/flashrt-engine --model $M --ids $FLASHRT/bench/reference/w9-ids.json --gen 384"
P(){ wait_vram; $DB --label sw136-P-plain-r$1 --log $O/P$1.log 2>&1 | tee -a $O/sw136-w9.out; }
G(){ wait_vram; $DB --label sw136-G-spec2-greedy-r$1 --log $O/G$1.log -- --mtp $D --spec 2 --draft-vocab $V 2>&1 | tee -a $O/sw136-w9.out; }
P 1; G 1; G 2; P 2; P 3; G 3
echo ALLDONE $(date +%T)
