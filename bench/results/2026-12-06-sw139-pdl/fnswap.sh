#!/bin/bash
# sw139f: Flash-Next PDL on/off in both window orders (windows d, e ran PDL on first only, and
# Flash-Next's adaptive cache warms over the run: the later windows are faster). Before: sw139e:
# which dependent-launch family costs Flash-Next ~1.5% (window d)? fr_bench --pdl-ab
# with FLASHRT_PDL_MASK leaving one family out (1 hc, 2 GDN, 4 MoE combine, 8 attention, 16
# router/MoE). 4 KiB arena (FLASHRT_ARENA_PAGES=4k) throughout; then Qwen4 on the 4 KiB arena.
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
FN=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
B=$FLASHRT/build-qwen4
O=$BENCH/sw139/f; mkdir -p $O; rm -f $O/ABORT; cd $BENCH/sw134
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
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
arms() { echo "on $(grep "PDL on" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")| off $(grep "PDL off" $1 | grep -oE "[0-9.]+ tok/s" | grep -oE "^[0-9.]+" | tr "\n" " ")"; }
export FLASHRT_ARENA_PAGES=4k FLASHRT_PLE_RAM=wait
for r in 1 2; do for sw in "" "--ab-swap"; do
  tag=r$r${sw:+-swap}
  settle; check_abort
  $B/fr_bench $FN --ids wiki.ids.txt --n-prompt 2048 --prefill-chunk auto --gen 128 --windows 6 --kv q8 --pdl-ab $sw > $O/fn-$tag.log 2>&1
  echo "fn $tag: $(arms $O/fn-$tag.log)"
done; done
echo "ALLDONE $(date +%T)"
