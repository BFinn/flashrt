#!/bin/bash
# sw138c: the table load alone (CPU only, fr_ple --ram 1): its time, the memory pressure it
# causes (after sw138b's loads with MADV_HUGEPAGE held full avg10 at 50-60%), and the rows from
# RAM against the SSD's bytes. The live server is stopped for the room.
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw138/c; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=30 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
echo "pressure before: $(cat /proc/pressure/memory | tr '\n' ' ')"
sleep 20; echo "pressure after 20 s: $(grep full /proc/pressure/memory)"
step "fr_ple --ram 1, twice"
for r in 1 2; do
  timeout 300 $B/fr_ple $Q --ids wiki.ids.txt --n 32768 --ram 1 > $O/ple-ram-r$r.log 2>&1; echo "rc=$?"
  grep -E "RAM|verify|decode|fr_ple" $O/ple-ram-r$r.log
  check_abort
  sleep 15
done
echo "ALLDONE $(date +%T)"
