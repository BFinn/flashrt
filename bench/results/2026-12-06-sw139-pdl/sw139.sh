#!/bin/bash
# sw139: programmatic dependent launches across the decode chain (hc mix, GDN, MoE, attention).
# In one process, windows alternating PDL on / off (fr_bench --pdl-ab; both orders, --ab-swap),
# KLD on every path (must not move), Flash-Next, the PLE A/B of sw138 in the other order, checks.
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
SV=$B/server-target/release/flashrt-server
O=$BENCH/sw139; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() {   # arms <log> <label A> <label B>: the tok/s of the windows tagged A, then B
  echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"
}

check_abort; step "decode 2K, PDL on/off in one process (3 runs x 8 windows, each order)"
for r in 1 2 3; do for sw in "" "--ab-swap"; do
  tag=r$r${sw:+-swap}
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --pdl-ab $sw > $O/pdl-$tag.log 2>&1
  echo "$tag: $(arms $O/pdl-$tag.log "PDL on" "PDL off")"; check_abort
done; done

check_abort; step "MTP spec 2 at 2K, PDL on/off (2 runs x 6 windows, each order)"
for r in 1 2; do for sw in "" "--ab-swap"; do
  tag=r$r${sw:+-swap}
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $D --spec 2 --draft-vocab $R --pdl-ab $sw > $O/mtp-$tag.log 2>&1
  echo "$tag: $(arms $O/mtp-$tag.log "PDL on" "PDL off")"; check_abort
done; done

check_abort; step "32K decode, PDL on/off (one run x 4 windows, each order)"
for sw in "" "--ab-swap"; do
  tag=32k${sw:+-swap}
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 32768 --prefill-chunk auto --gen 128 --windows 4 --kv q8 --pdl-ab $sw > $O/$tag.log 2>&1
  echo "$tag: $(arms $O/$tag.log "PDL on" "PDL off") | $(grep -oE "prefill: .*tok/s" $O/$tag.log | head -1)"; check_abort
done

check_abort; step "sw138's PLE A/B in the other order (2 runs x 8 windows)"
for r in 1 2; do
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --ple-ab --ab-swap > $O/ple-swap-r$r.log 2>&1
  echo "r$r: $(arms $O/ple-swap-r$r.log "PLE from RAM" "PLE from SSD")"; check_abort
done

check_abort; step "KLD with PDL: decode path, verify windows, prefill path; Flash-Next"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $O/kld-dec.log 2>&1; echo "decode: $(grep "KLD mean" $O/kld-dec.log)"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 --window 3 > $O/kld-win3.log 2>&1; echo "win3: $(grep "KLD mean" $O/kld-win3.log)"
$B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --kv q8 --prefill-chunk 8192 > $O/kld-prefill.log 2>&1; echo "prefill: $(grep "KLD mean" $O/kld-prefill.log)"
$B/fr_kld $FN $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 > $O/fn-kld.log 2>&1; echo "Flash-Next: $(grep "KLD mean" $O/fn-kld.log)"

check_abort; step "Flash-Next decode, PDL on/off (2 runs x 6 windows)"
for r in 1 2; do
  $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --pdl-ab > $O/fn-pdl-r$r.log 2>&1
  echo "fn r$r: $(arms $O/fn-pdl-r$r.log "PDL on" "PDL off")"; check_abort
done

check_abort; step "GPU tests, engine and server smoke"
( cd $B && FLASHRT_TEST_MODEL=$FN ctest 2>&1 | tail -3 )
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt > $O/engine-smoke.txt 2>&1; echo "engine_smoke rc=$?"
wait_vram
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt -- --mtp $D --spec 2 --draft-vocab $R > $O/engine-smoke-mtp.txt 2>&1; echo "engine_smoke mtp rc=$?"
wait_vram
FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt --reuse --n 9000 -- --prefill-chunk 2048 --ckpt-interval 2048 > $O/engine-smoke-reuse.txt 2>&1; echo "engine_smoke --reuse rc=$?"
wait_vram
check_abort
unset FLASHRT_PLE_RAM
systemd-run --user --unit=fr-server-sw139 --collect -p MemoryMax=56G bash -c "$SV --model $Q --port 8090 --engine $B/flashrt-engine \
  --engine-arg $Q --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 --engine-arg --draft-vocab --engine-arg $R \
  --engine-arg --ctx --engine-arg 65536 > $O/server.log 2>&1"
ok=0
for i in $(seq 450); do
  if curl -sf http://127.0.0.1:8090/v1/models > /dev/null; then ok=1; break; fi
  sleep 2
done
echo "server ready=$ok after $((i * 2)) s"
[ $ok = 1 ] && timeout 1200 python3 $FLASHRT/bench/server_smoke.py --url http://127.0.0.1:8090 > $O/smoke.txt 2>&1; echo "smoke rc=$?"
tail -2 $O/smoke.txt
grep -E "memguard|PLE table" $O/server.log
systemctl --user stop fr-server-sw139
wait_vram
check_abort; echo "ALLDONE $(date +%T)"
