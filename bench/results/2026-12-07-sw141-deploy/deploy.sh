#!/bin/bash
# sw141: deploy 78b9063 (sw138 memory guard + PLE table in RAM, sw139 PDL + 4 KiB arena, sw140) to the
# live flashrt-server (Flash-Next, port 8082). The old install stays for rollback; rolled back
# automatically if the server is not ready in 15 min or the smoke fails. Memory pressure logged.
set -u
V=78b9063; OLD=$(readlink -f $HOME/opt/flashrt/current)
B=$FLASHRT/build-qwen4
O=$BENCH/sw141; mkdir -p $O
U=$HOME/.config/systemd/user/flashrt-server.service
KEY=$HOME/.config/flashrt/api-key
[ "$(cd $FLASHRT && git log -1 --format=%h)" = $V ] || { echo "source tree is not $V"; exit 1; }
pgrep -x fr_bench >/dev/null || pgrep -x fr_kld >/dev/null && { echo "a benchmark is running"; exit 1; }
psi_log() { while :; do echo "$(date +%T) $(awk '/^full/ {sub("avg10=", "", $2); print $2}' /proc/pressure/memory) $(awk '/^full/ {sub("avg10=", "", $2); print $2}' /sys/fs/cgroup/user.slice/user-1000.slice/memory.pressure) $(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)" >> $O/psi.log; sleep 1; done; }
psi_log & PSI_PID=$!; trap 'kill $PSI_PID 2>/dev/null' EXIT
echo "START $(date +%T), old install $OLD"
# install
D=$HOME/opt/flashrt/$V; mkdir -p $D
install -m 755 $B/flashrt-engine $D/flashrt-engine
install -m 755 $B/server-target/release/flashrt-server $D/flashrt-server
install -m 644 $FLASHRT/bench/reference/mtp-vocab-ranks.txt $D/mtp-vocab-ranks.txt
sha256sum $D/* | sed "s#$HOME#~#" > $O/install.sha256
# the unit: the guard's exit code 75 is not restarted into
cp $U $O/unit.before
if ! grep -q RestartPreventExitStatus=75 $U; then
  sed -i 's/^# Restart=on-failure restarts the pair\.$/# Restart=on-failure restarts the pair, except after the memory guard'"'"'s kill switch (exit 75)./' $U
  sed -i 's/^MemoryMax=56G$/MemoryMax=56G\n# 75: the engine'"'"'s memory guard stopped inference (core\/mem_guard.hpp); do not restart into it\nRestartPreventExitStatus=75/' $U
fi
diff $O/unit.before $U > $O/unit.diff; cat $O/unit.diff
systemctl --user daemon-reload
ready() { python3 - "$KEY" <<'PY'
import sys, urllib.request
k = open(sys.argv[1]).read().strip()
try:
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8082/v1/models", headers={"Authorization": "Bearer " + k}), timeout=5)
    sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
}
start_and_wait() {
  local t0=$(date +%s)
  systemctl --user restart flashrt-server
  for i in $(seq 450); do ready && { echo "ready after $(( $(date +%s) - t0 )) s"; return 0; }; sleep 2; done
  return 1
}
rollback() {
  echo "ROLLBACK to $OLD: $1"
  ln -sfn $OLD $HOME/opt/flashrt/current; start_and_wait; exit 1
}
T0=$(date +%T)
ln -sfn $D $HOME/opt/flashrt/current
echo "== restart on $V ($(date +%T))"
start_and_wait || rollback "not ready in 15 min"
journalctl --user -u flashrt-server --since "$T0" --no-pager -o cat | grep -E "memguard|PLE table|registered|arena|error|Error" | head -20
echo "== server smoke ($(date +%T))"
timeout 1200 python3 $FLASHRT/bench/server_smoke.py --url http://127.0.0.1:8082 --key-file $KEY > $O/smoke.txt 2>&1; rc=$?
grep -cE "^ok" $O/smoke.txt | sed 's/^/ok lines: /'; grep -E "^FAIL|all checks" $O/smoke.txt
[ $rc = 0 ] || rollback "smoke rc=$rc"
sleep 30
awk -v t0="$T0" '$1 >= t0 {if ($2 > h) h = $2; if ($3 > s) s = $3; if (m == "" || $4 < m) m = $4} END {printf "peak pressure host %.1f%%, user slice %.1f%%, lowest MemAvailable %d GiB\n", h, s, m}' $O/psi.log
systemctl --user is-active flashrt-server; readlink -f $HOME/opt/flashrt/current
echo "ALLDONE $(date +%T)"
