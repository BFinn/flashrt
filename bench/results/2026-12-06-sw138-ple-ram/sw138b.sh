#!/bin/bash
# sw138b: the PLE table in RAM against reads from the SSD. In one process (fr_bench --ple-ab:
# windows alternate RAM, SSD, ...; a process's speed varies by ~5%, so this is the comparison),
# (sw138b2: the A/B toggles the RAM copy instead of reloading it; the load uses 4 KiB pages)
# and as separate arms (FLASHRT_PLE_RAM=wait vs 0: RSS, prefill). KLD from RAM; the memory guard
# in a live run (made-up readings); the engine and server checks. (sw138, the first window: the
# guard released the table at every start, see the README.)
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
B=$FLASHRT/build-qwen4
SV=$B/server-target/release/flashrt-server
O=$BENCH/sw138/b2; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
tok() { grep -oE "[0-9.]+ tok/s \((fast|spec)" $1 | grep -oE "^[0-9.]+" | tr "\n" " "; }
arm_env() { [ $1 = ram ] && echo wait || echo 0; }
rss_peak() { grep -oE "peak RSS [0-9.]+ GiB" $1 | tail -1; }
run() {   # run <log> <cmd...>: the command with its peak RSS appended to the log
  local log=$1; shift
  /usr/bin/time -f "peak RSS %M KiB" "$@" > $log 2>&1; local rc=$?
  awk '/peak RSS/ {printf "peak RSS %.2f GiB\n", $3 / 1048576}' $log >> $log
  return $rc
}

check_abort; step "decode 2K in one process: windows alternate RAM, SSD (3 runs x 8 windows)"
for r in 1 2 3; do
  FLASHRT_PLE_RAM=wait $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --ple-ab > $O/ab-r$r.log 2>&1
  echo "ab r$r: RAM $(grep "PLE from RAM" $O/ab-r$r.log | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| SSD $(grep "PLE from SSD" $O/ab-r$r.log | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"
done

check_abort; step "separate arms at 2K, 2 rounds (RSS, the log lines)"
for r in 1 2; do for arm in ssd ram; do
  FLASHRT_PLE_RAM=$(arm_env $arm) run $O/d2k-$arm-r$r.log $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 3 --kv q8
  echo "2k $arm r$r: $(tok $O/d2k-$arm-r$r.log) | $(rss_peak $O/d2k-$arm-r$r.log) | $(grep -h "PLE table\|memguard" $O/d2k-$arm-r$r.log)"; done; done
for r in 1 2; do cmp -s <(grep "^tokens:" $O/d2k-ssd-r$r.log) <(grep "^tokens:" $O/d2k-ram-r$r.log) && echo "r$r tokens: same" || echo "r$r tokens: DIFFER"; done

check_abort; step "MTP spec 2 at 2K, in one process (2 runs x 6 windows)"
for r in 1 2; do
  FLASHRT_PLE_RAM=wait $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --mtp $D --spec 2 --draft-vocab $R --ple-ab > $O/mtp-ab-r$r.log 2>&1
  echo "mtp ab r$r: RAM $(grep "PLE from RAM" $O/mtp-ab-r$r.log | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| SSD $(grep "PLE from SSD" $O/mtp-ab-r$r.log | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"
done

check_abort; step "32K: prefill and decode"
for arm in ssd ram; do
  FLASHRT_PLE_RAM=$(arm_env $arm) run $O/d32k-$arm.log $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 32768 --prefill-chunk auto --gen 128 --windows 2 --kv q8
  echo "32k $arm: $(tok $O/d32k-$arm.log) | $(grep -oE "prefill: .*tok/s" $O/d32k-$arm.log | head -1) | $(rss_peak $O/d32k-$arm.log) | $(grep -h "PLE table" $O/d32k-$arm.log)"; done

check_abort; step "KLD from RAM: decode path, verify windows"
FLASHRT_PLE_RAM=wait $B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 > $O/kld-ram.log 2>&1; echo "decode: $(grep "KLD mean" $O/kld-ram.log) | $(grep -h "PLE table" $O/kld-ram.log)"
FLASHRT_PLE_RAM=wait $B/fr_kld $Q kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 --prefill-chunk 4096 --window 3 > $O/kld-ram-win3.log 2>&1; echo "win3: $(grep "KLD mean" $O/kld-ram-win3.log) | $(grep -h "PLE table" $O/kld-ram-win3.log)"

check_abort; step "memory guard drill: made-up MemAvailable, 30 -> 3 GiB (soft) -> 1 GiB (hard)"
G=$O/guard; mkdir -p $G
mi() { printf 'MemTotal: 64455096 kB\nMemAvailable: %d kB\n' $(( $1 * 1048576 )) > $G/meminfo.tmp; mv $G/meminfo.tmp $G/meminfo; }
mi 30
FLASHRT_PLE_RAM=wait FLASHRT_MEM_MEMINFO=$G/meminfo FLASHRT_MEM_GRACE_MS=60000 \
  $B/fr_bench $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 1024 --windows 8 --kv q8 > $O/guard-bench.log 2>&1 &
pid=$!
rss() { awk '/VmRSS/ {printf "%.2f GiB", $2 / 1048576}' /proc/$pid/status 2>/dev/null; }
for _ in $(seq 300); do grep -q "window 1," $O/guard-bench.log && break; sleep 0.5; done
echo "window 1 done, RSS $(rss); MemAvailable -> 3 GiB"; mi 3
for _ in $(seq 300); do grep -q "window 3," $O/guard-bench.log && break; sleep 0.5; done
echo "window 3 done, RSS $(rss); MemAvailable -> 1 GiB"; mi 1
wait $pid; echo "fr_bench rc=$?"
grep -E "memguard|PLE table|decode:|stopped|error" $O/guard-bench.log
wait_vram

check_abort; step "the kill switch on an idle engine: exit code 75"
mi 1
FLASHRT_MEM_MEMINFO=$G/meminfo FLASHRT_MEM_GRACE_MS=2000 timeout 280 $B/flashrt-engine $Q < <(sleep 290) > $O/guard-engine.log 2>&1; echo "engine rc=$? (75: the guard's exit)"
grep -E "memguard|PLE table" $O/guard-engine.log
wait_vram

check_abort; step "engine smoke (PLE table loading in the background: the default)"
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt > $O/engine-smoke.txt 2>&1; echo "engine_smoke rc=$?"
wait_vram
timeout 900 python3 $FLASHRT/bench/engine_smoke.py $B/flashrt-engine $Q --ids $BENCH/sw134/wiki.ids.txt -- --mtp $D --spec 2 --draft-vocab $R > $O/engine-smoke-mtp.txt 2>&1; echo "engine_smoke mtp rc=$?"
wait_vram

check_abort; step "server smoke (MemoryMax=56G, as the live unit)"
systemd-run --user --unit=fr-server-sw138b --collect -p MemoryMax=56G bash -c "$SV --model $Q --port 8090 --engine $B/flashrt-engine \
  --engine-arg $Q --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 --engine-arg --draft-vocab --engine-arg $R \
  --engine-arg --ctx --engine-arg 65536 > $O/server.log 2>&1"
ok=0
for i in $(seq 450); do
  if curl -sf http://127.0.0.1:8090/v1/models > /dev/null; then ok=1; break; fi
  sleep 2
done
echo "server ready=$ok after $((i * 2)) s"
[ $ok = 1 ] && timeout 1200 python3 $FLASHRT/bench/server_smoke.py --url http://127.0.0.1:8090 > $O/smoke.txt 2>&1; echo "smoke rc=$?"
tail -3 $O/smoke.txt
grep -E "memguard|PLE table" $O/server.log
systemctl --user stop fr-server-sw138b
wait_vram
check_abort; echo "ALLDONE $(date +%T)"
