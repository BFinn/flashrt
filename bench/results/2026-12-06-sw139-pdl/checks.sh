#!/bin/bash
# sw139g: the checks on the build as committed (4 KiB arena by default, the dependent launches on):
# GPU ctest (Flash-Next's GGUF), engine smoke plain / MTP / reuse, server smoke, memory pressure
# logged throughout. Before: sw139d: Flash-Next's start with the expert arena in 4 KiB pages (FLASHRT_ARENA_PAGES=4k): the
# memory pressure it causes (sampled every second, host and user-1000.slice), then its KLD and
# decode with the dependent launches (PDL on/off windows). Windows b and c (THP arena): the start
# reached 48-49% host, 50-51% user slice, and the watchdog stopped it.
set -u
source $FLASHRT/bench/p0/lib.sh
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
SV=$B/server-target/release/flashrt-server
O=$BENCH/sw139/g; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
psi_log() { while :; do echo "$(date +%T) $(awk '/^full/ {sub("avg10=", "", $2); print $2}' /proc/pressure/memory) $(awk '/^full/ {sub("avg10=", "", $2); print $2}' /sys/fs/cgroup/user.slice/user-1000.slice/memory.pressure) $(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)" >> $O/psi.log; sleep 1; done; }
psi_log & PSI_PID=$!
trap 'kill $PSI_PID 2>/dev/null; trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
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
peak() { awk -v t0="$1" '$1 >= t0 {if ($2 > h) h = $2; if ($3 > s) s = $3} END {printf "peak pressure host %.1f%%, user slice %.1f%%", h, s}' $O/psi.log; }
t=$(date +%T)
settle; step "GPU ctest"
( cd $B && FLASHRT_TEST_MODEL=$FN ctest 2>&1 | tail -3 ); echo "$(peak $t)"
check_abort
settle; t=$(date +%T); step "engine smoke"
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt > $O/engine-smoke.txt 2>&1; echo "engine_smoke rc=$?"
wait_vram
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt -- --mtp $D --spec 2 --draft-vocab $R > $O/engine-smoke-mtp.txt 2>&1; echo "engine_smoke mtp rc=$?"
wait_vram
FLASHRT_TEST_HOOKS=1 timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt --reuse --n 9000 -- --prefill-chunk 2048 --ckpt-interval 2048 > $O/engine-smoke-reuse.txt 2>&1; echo "engine_smoke --reuse rc=$?"
wait_vram; echo "$(peak $t)"
check_abort
settle; t=$(date +%T); step "server smoke (MemoryMax=56G)"
systemd-run --user --unit=fr-server-sw139g --collect -p MemoryMax=56G bash -c "$SV --model $Q --port 8090 --engine $B/flashrt-engine \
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
grep -E "memguard|PLE table|registered" $O/server.log
systemctl --user stop fr-server-sw139g
wait_vram; echo "$(peak $t)"
echo "ALLDONE $(date +%T)"
