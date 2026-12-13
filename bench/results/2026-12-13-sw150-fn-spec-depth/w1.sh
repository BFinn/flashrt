#!/bin/bash
# sw150 window 1: MTP draft depth for Qwen3.8-Flash-Next (GSQ-RCO Q2_0) on real traffic, sw149's
# method. Part A records Flash-Next's own greedy outputs on sw149's four corpora (code, tools,
# agent, reasoning) through a tracing flashrt-server configured as the live unit (MTP spec 2, the
# default context). Part B replays them forced through flashrt-engine at plain, spec 1, 2 and 3,
# one engine process per run, order plain 1 2 3 3 2 1 plain, each under MemoryMax=56G like the
# live unit. spec_sum.py makes the tables and spec 3's depth curve.
set -u
source $FLASHRT/bench/p0/lib.sh
M=$DATA/flashnext-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
D=$DATA/flashnext-gsq-q2_0/mtp-Flash-Next-Q8_0-noembd.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
SV=$FLASHRT/server/target/release/flashrt-server
E=$FLASHRT/build/flashrt-engine
B=$FLASHRT/bench
P=$BENCH/evalplus-venv/bin/python
Q1=$BENCH/q1
U=http://127.0.0.1:8090
O=$BENCH/sw150/w1; T=$BENCH/sw150/traces; mkdir -p $O $T; rm -f $O/ABORT
A=$BENCH/sw149/aime4   # AIME 2025 I problems 1-4, as sw149
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'systemctl --user stop fr-server-sw150 2>/dev/null; trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT

serve() {   # serve CORPUS: a fresh server tracing into $T/CORPUS
  systemctl --user stop fr-server-sw150 2>/dev/null; wait_vram
  rm -rf $T/$1; mkdir -p $T/$1
  systemd-run --user --unit=fr-server-sw150 --collect -p MemoryMax=56G bash -c "$SV --model $M --host 127.0.0.1 --port 8090 \
    --trace-dir $T/$1 --engine $E --engine-arg $M --engine-arg --mtp --engine-arg $D \
    --engine-arg --spec --engine-arg 2 --engine-arg --draft-vocab --engine-arg $R > $O/server-$1.log 2>&1"
  local i
  for i in $(seq 450); do curl -sf $U/v1/models > /dev/null && { echo "server ($1) ready after $((i * 2)) s"; return 0; }; sleep 2; done
  echo "server ($1) did not start"; exit 1
}
count() { cat $T/$1/trace-*.jsonl 2>/dev/null | python3 -c "
import json, sys
n = ids = gen = 0
for line in sys.stdin:
    t = json.loads(line); n += 1
    o = t['output'].get('ids') or []
    ids += bool(o and t['prompt'].get('ids')); gen += len(o)
print(f'$1 traces: {n} lines, {ids} with ids, {gen} output tokens')"; }

step "A1 code: HumanEval+, first 40, greedy, thinking off"
serve code
$P $B/evalplus_eval.py --url $U --dataset humaneval --n 40 --out $O/code.jsonl --label sw150-code > $O/code.out 2>&1; echo "rc=$?"
$P $B/evalplus_eval.py --score $O/code.jsonl --dataset humaneval 2>&1 | tail -1
$P $B/evalplus_eval.py --compare $Q1/flashrt-humaneval.jsonl $O/code.jsonl 2>&1 | tail -5
count code; check_abort

step "A2 tools: BFCL, 12 per category, greedy, thinking off"
serve tools
python3 $B/bfcl_eval.py --url $U --data $Q1/bfcl --max-per-cat 12 --out $O/tools.jsonl --label sw150-tools > $O/tools.out 2>&1; echo "rc=$?"
tail -2 $O/tools.out
python3 $B/bfcl_eval.py --compare $Q1/flashrt-bfcl.jsonl $O/tools.jsonl 2>&1 | tail -4
count tools; check_abort

step "A3 agent: 12 turns over the source tree, temperature 0"
serve agent
python3 $B/agent_trace.py --repo $FLASHRT --url $U --turns 12 --temperature 0 --label sw150-agent > $O/agent.out 2>&1; echo "rc=$?"
grep -E "turn +(0|11) " $O/agent.out | cut -c1-200
count agent; check_abort

step "A4 reasoning: AIME 2025 I problems 1-4, 1 sample, temperature 0, 8,192 tokens"
serve reasoning
python3 $B/aime_eval.py --url $U --data $A --out $O/reasoning.jsonl --samples 1 --temperature 0 --max-tokens 8192 > $O/reasoning.out 2>&1
echo "rc=$?"
python3 $B/aime_eval.py --score $O/reasoning.jsonl 2>&1 | tail -3
count reasoning
systemctl --user stop fr-server-sw150; wait_vram; check_abort

CORPORA="--corpus code=$T/code --corpus tools=$T/tools --corpus agent=$T/agent --corpus reasoning=$T/reasoning"
run=0
for k in 0 1 2 3 3 2 1 0; do
  run=$((run + 1))
  if [ $k = 0 ]; then lab=plain; args=""; else lab=spec$k; args="--mtp $D --spec $k --draft-vocab $R"; fi
  step "B run $run: $lab, forced, all corpora"
  f=$O/replay-$lab-r$run
  timeout 3600 systemd-run --user --scope --quiet -p MemoryMax=56G python3 $B/spec_replay.py $E $M $CORPORA --label $lab \
    --out $f.jsonl --engine-log $f.err -- $args > $f.txt 2>&1
  rc=$?; echo "rc=$rc"; tail -6 $f.txt
  grep -E "expert cache" $f.err | head -1
  wait_vram
  [ $rc = 0 ] || { echo "run $run failed; stopping"; exit 1; }
  check_abort
done
python3 $B/spec_sum.py --base spec2 $O/replay-*-r*.jsonl > $O/spec-sum.txt 2>&1; echo "spec_sum rc=$?"
python3 $B/spec_sum.py --base spec2 --md $O/replay-*-r*.jsonl > $O/spec-sum.md 2>&1
cat $O/spec-sum.txt
echo "ALLDONE $(date +%T)"
