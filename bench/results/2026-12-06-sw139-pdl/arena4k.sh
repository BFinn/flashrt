#!/bin/bash
# sw139d: Flash-Next's start with the expert arena in 4 KiB pages (FLASHRT_ARENA_PAGES=4k): the
# memory pressure it causes (sampled every second, host and user-1000.slice), then its KLD and
# decode with the dependent launches (PDL on/off windows). Windows b and c (THP arena): the start
# reached 48-49% host, 50-51% user slice, and the watchdog stopped it.
set -u
source $FLASHRT/bench/p0/lib.sh
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw139/d; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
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
export FLASHRT_ARENA_PAGES=4k
settle; t=$(date +%T); step "Flash-Next KLD, 4 KiB arena"
$B/fr_kld $FN $BENCH/kld/kl8k-f16.bin --ctx 8192 --chunks 2 --batch 64 --fast --kv q8 > $O/fn-kld.log 2>&1; echo "Flash-Next: $(grep "KLD mean" $O/fn-kld.log) | $(grep -h "registered\|arena" $O/fn-kld.log | head -1) | $(peak $t)"
check_abort
for r in 1 2; do
  settle; t=$(date +%T); step "Flash-Next decode, PDL on/off, run $r"
  $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --pdl-ab > $O/fn-pdl-r$r.log 2>&1
  echo "fn r$r: PDL on $(grep "PDL on" $O/fn-pdl-r$r.log | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| PDL off $(grep "PDL off" $O/fn-pdl-r$r.log | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $(grep -h "registered" $O/fn-pdl-r$r.log | head -1) | $(peak $t)"
  check_abort
done
echo "ALLDONE $(date +%T)"
