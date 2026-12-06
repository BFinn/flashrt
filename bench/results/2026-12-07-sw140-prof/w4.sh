#!/bin/bash
# sw140 window 4: which L2-ahead site costs (FLASHRT_L2_AHEAD_SITES), and the eviction hint of the
# existing prefetches (sw137/sw139: evict_last; a build with evict_normal), alternating processes
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw140; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=40 take_gpu
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
export FLASHRT_PLE_RAM=wait
arms() { echo "$2 $(grep "$2" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| $3 $(grep "$3" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
step "L2 ahead per site (1 GDN delta, 2 attention, 4 router), on/off in one process"
for m in 1 2 4; do
  FLASHRT_L2_AHEAD_SITES=$m $O/fr_bench.evlast $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --pf-ab > $O/site$m.log 2>&1
  echo "site $m: $(arms $O/site$m.log "L2 ahead on" "L2 ahead off")"; check_abort
done
step "the existing prefetches' hint: evict_last (as committed) against evict_normal, L2 ahead off, alternating processes (3 rounds)"
for r in 1 2 3; do for v in evlast evnorm; do
  FLASHRT_L2_AHEAD=0 $O/fr_bench.$v $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 4 --kv q8 > $O/hint-$v-r$r.log 2>&1
  echo "$v r$r: $(grep -oE "[0-9.]+ tok/s \(fast" $O/hint-$v-r$r.log | grep -oE "^[0-9.]+" | tr '\n' ' ')"; check_abort
done; done
step "L2 ahead with evict_normal everywhere, on/off in one process"
$O/fr_bench.evnorm $Q --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 8 --kv q8 --pf-ab > $O/pf-evnorm.log 2>&1
echo "evnorm: $(arms $O/pf-evnorm.log "L2 ahead on" "L2 ahead off")"
echo ALLDONE $(date +%T)
