#!/bin/bash
# sw139b (run as window c): the steps after window a's watchdog stop (Flash-Next onward). sw139: programmatic dependent launches across the decode chain (hc mix, GDN, MoE, attention).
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
O=$BENCH/sw139/c; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
WD_LIMIT=45   # Flash-Next's start (a 38 GB arena) alone reaches ~31% on the host (window a)
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
# Flash-Next's 38 GB pinned arena takes a while to give back (bench/p0/lib.sh): before each
# Flash-Next process, wait for 50 GB available and host pressure under 2% (window b: a load
# started while the stopped live server was still releasing reached 49% host, 51% user slice)
settle() {
  for _ in $(seq 300); do
    local a p
    a=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
    p=$(awk '/^full/ {sub("avg10=", "", $2); print $2}' /proc/pressure/memory)
    awk -v a=$a -v p=$p 'BEGIN {exit !(a >= 50 && p < 2)}' && return 0
    sleep 2
  done
  echo "the host did not settle in 600 s"; exit 1
}
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() {   # arms <log> <label A> <label B>: the tok/s of the windows tagged A, then B
  echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"
}

check_abort; step "KLD with PDL: Flash-Next"
settle; $B/fr_kld $FN $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 > $O/fn-kld.log 2>&1; echo "Flash-Next: $(grep "KLD mean" $O/fn-kld.log)"

check_abort; step "Flash-Next decode, PDL on/off (2 runs x 6 windows)"
for r in 1 2; do
  settle; $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --pdl-ab > $O/fn-pdl-r$r.log 2>&1
  echo "fn r$r: $(arms $O/fn-pdl-r$r.log "PDL on" "PDL off")"; check_abort
done

check_abort; step "GPU tests, engine and server smoke"
settle; ( cd $B && FLASHRT_TEST_MODEL=$FN ctest 2>&1 | tail -3 )
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt > $O/engine-smoke.txt 2>&1; echo "engine_smoke rc=$?"
wait_vram
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt -- --mtp $D --spec 2 --draft-vocab $R > $O/engine-smoke-mtp.txt 2>&1; echo "engine_smoke mtp rc=$?"
wait_vram
FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt --reuse --n 9000 -- --prefill-chunk 2048 --ckpt-interval 2048 > $O/engine-smoke-reuse.txt 2>&1; echo "engine_smoke --reuse rc=$?"
wait_vram
check_abort
unset FLASHRT_PLE_RAM
systemd-run --user --unit=fr-server-sw139c --collect -p MemoryMax=56G bash -c "$SV --model $Q --port 8090 --engine $B/flashrt-engine \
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
systemctl --user stop fr-server-sw139c
wait_vram
check_abort; echo "ALLDONE $(date +%T)"
