# sourced by the sw138 scripts: a second line of defence beside the engine's own guard. Every
# second, if the host's or user-1000.slice's memory pressure (full avg10) reaches $WD_LIMIT
# (30; systemd-oomd acts on user-1000.slice at 60% held 20 s), SIGKILL the benchmark tools and
# leave $O/ABORT, which the scripts check between steps.
WD_LIMIT=${WD_LIMIT:-30}
wd_psi() { awk '/^full/ {sub("avg10=", "", $2); print $2}' "$1" 2>/dev/null || echo 0; }
watchdog() {
  while :; do
    local a b
    a=$(wd_psi /proc/pressure/memory)
    b=$(wd_psi /sys/fs/cgroup/user.slice/user-1000.slice/memory.pressure)
    if awk -v a="$a" -v b="$b" -v l="$WD_LIMIT" 'BEGIN {exit !(a >= l || b >= l)}'; then
      pkill -9 -x fr_bench; pkill -9 -x fr_kld; pkill -9 -x fr_ple; pkill -9 -f "build-qwen4/flashrt-engine"
      echo "WATCHDOG $(date +%T): memory pressure host $a%, user slice $b%; killed the tools" | tee -a $O/ABORT
      sleep 5
    fi
    sleep 1
  done
}
watchdog & WD_PID=$!
trap_wd() { kill $WD_PID 2>/dev/null; }
check_abort() { if [ -f $O/ABORT ]; then echo "aborted: $(cat $O/ABORT)"; exit 1; fi; }
