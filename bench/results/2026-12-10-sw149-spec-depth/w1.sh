#!/bin/bash
# sw149 window 1: record the corpora. A flashrt-server on Phase 0's build (Qwen4-35B-A3B, MTP spec 2),
# started once per corpus with --trace-dir $BENCH/sw149/traces/<corpus>, so each corpus is its own
# directory for spec_replay.py. Then each harness's own score, next to q1's where q1 ran the same
# items with the same settings (HumanEval+ and BFCL: greedy, thinking off).
set -u
source $FLASHRT/bench/p0/lib.sh
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
R=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
SV=$FLASHRT/server/target/release/flashrt-server
B=$FLASHRT/bench
P=$BENCH/evalplus-venv/bin/python
Q1=$BENCH/q1
U=http://127.0.0.1:8090
CTX=131072   # the agent corpus grows to ~40K (est.); the replays use the same --ctx
O=$BENCH/sw149/w1; T=$BENCH/sw149/traces; mkdir -p $O $T; rm -f $O/ABORT
# AIME: the plan's 4 problems, the first four of AIME 2025 I
A=$BENCH/sw149/aime4; mkdir -p $A; head -4 $Q1/aime2025/aime2025-I.jsonl > $A/aime2025-I.jsonl; : > $A/aime2025-II.jsonl
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'systemctl --user stop fr-server-sw149 2>/dev/null; trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT

serve() {   # serve CORPUS: a fresh server tracing into $T/CORPUS
  systemctl --user stop fr-server-sw149 2>/dev/null; wait_vram
  rm -rf $T/$1; mkdir -p $T/$1
  systemd-run --user --unit=fr-server-sw149 --collect -p MemoryMax=56G bash -c "$SV --model $Q --host 127.0.0.1 --port 8090 \
    --trace-dir $T/$1 --engine $FLASHRT/build/flashrt-engine --engine-arg $Q --engine-arg --mtp --engine-arg $D \
    --engine-arg --spec --engine-arg 2 --engine-arg --draft-vocab --engine-arg $R --engine-arg --ctx --engine-arg $CTX \
    > $O/server-$1.log 2>&1"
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

step "code: HumanEval+, first 40, greedy, thinking off"
serve code
$P $B/evalplus_eval.py --url $U --dataset humaneval --n 40 --out $O/code.jsonl --label sw149-code > $O/code.out 2>&1; echo "rc=$?"
$P $B/evalplus_eval.py --score $O/code.jsonl --dataset humaneval 2>&1 | tail -1
$P $B/evalplus_eval.py --compare $Q1/q4-humaneval.jsonl $O/code.jsonl 2>&1 | tail -5
count code; check_abort

step "tools: BFCL, 12 per category, greedy, thinking off"
serve tools
python3 $B/bfcl_eval.py --url $U --data $Q1/bfcl --max-per-cat 12 --out $O/tools.jsonl --label sw149-tools > $O/tools.out 2>&1; echo "rc=$?"
tail -2 $O/tools.out
python3 $B/bfcl_eval.py --compare $Q1/q4-bfcl.jsonl $O/tools.jsonl 2>&1 | tail -4
count tools; check_abort

step "agent: 12 turns over the source tree, temperature 0"
serve agent
python3 $B/agent_trace.py --repo $FLASHRT --url $U --turns 12 --temperature 0 --label sw149-agent > $O/agent.out 2>&1; echo "rc=$?"
grep -E "turn +(0|11) " $O/agent.out | cut -c1-200
count agent; check_abort

step "reasoning: AIME 2025 I problems 1-4, 1 sample, temperature 0, 8,192 tokens"
serve reasoning
python3 $B/aime_eval.py --url $U --data $A --out $O/reasoning.jsonl --samples 1 --temperature 0 --max-tokens 8192 > $O/reasoning.out 2>&1
echo "rc=$?"
python3 $B/aime_eval.py --score $O/reasoning.jsonl 2>&1 | tail -3
count reasoning
systemctl --user stop fr-server-sw149; wait_vram
echo "ALLDONE $(date +%T)"
