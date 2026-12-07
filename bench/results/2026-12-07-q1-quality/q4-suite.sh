#!/bin/bash
# q1, Qwen4-35B-A3B arm: the same harnesses and settings as flashrt-suite.sh and aime-long.sh, on
# Qwen4-35B-A3B UD-IQ4_XS through the deployed flashrt build (16b40df), MTP spec 2. The live server
# (Flash-Next) is stopped for it and started again at the end.
set -u
source $FLASHRT/bench/p0/lib.sh
cd $BENCH/q1
O=$BENCH/q1; rm -f $O/ABORT
F=$HOME/opt/flashrt/current
Q=$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
D=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
U=http://127.0.0.1:8090
P=$BENCH/evalplus-venv/bin/python
NEED_RAM_GB=45 take_gpu
WD_LIMIT=40
source $FLASHRT/bench/results/2026-12-06-sw138-ple-ram/watchdog.sh
trap 'systemctl --user stop fr-server-q4 2>/dev/null; trap_wd; systemctl --user start flashrt-server; echo "RESTARTED_LIVE flashrt-server $(date +%T)"' EXIT
step "flashrt-server Qwen4-35B-A3B (MemoryMax=56G)"
systemd-run --user --unit=fr-server-q4 --collect -p MemoryMax=56G bash -c "$F/flashrt-server --model $Q --host 127.0.0.1 --port 8090 \
  --engine $F/flashrt-engine --engine-arg $Q --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 \
  --engine-arg --draft-vocab --engine-arg $F/mtp-vocab-ranks.txt --engine-arg --ctx --engine-arg 139264 > $O/q4-server.log 2>&1"
ok=0
for i in $(seq 450); do curl -sf $U/v1/models > /dev/null && { ok=1; break; }; sleep 2; done
echo "server ready=$ok after $((i * 2)) s"; [ $ok = 1 ] || exit 1
for th in false true; do
  curl -s $U/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"What is 17 * 23?"}],"max_tokens":2048,"temperature":0,"chat_template_kwargs":{"enable_thinking":'$th'}}' \
    | python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; print('thinking $th: reasoning', len(m.get('reasoning_content') or ''), 'chars, content', repr((m.get('content') or '')[-60:]))"
done
check_abort
for ds in humaneval mbpp; do
  $P evalplus_eval.py --url $U --dataset $ds --out q4-$ds.jsonl --label q4-$ds > q4-$ds.out 2>&1
  $P evalplus_eval.py --score q4-$ds.jsonl --dataset $ds 2>&1 | tail -1; check_abort
done
python3 gsm8k_eval.py --url $U --data $BENCH/gsm8k/test.jsonl --n 500 --out q4-gsm8k.jsonl --label q4 > q4-gsm8k.out 2>&1
tail -1 q4-gsm8k.out; check_abort
python3 bfcl_eval.py --url $U --data bfcl --max-per-cat 60 --out q4-bfcl.jsonl --label q4 > q4-bfcl.out 2>&1
python3 bfcl_eval.py --compare q4-bfcl.jsonl flashrt-bfcl.jsonl | grep -v "^items right"; check_abort
step "AIME 2025, 131,072-token budget"
python3 aime_eval.py --url $U --data aime2025 --out q4-aime.jsonl --samples 4 --max-tokens 131072 > q4-aime.out 2>&1
python3 aime_eval.py --score q4-aime.jsonl
echo "ALLDONE $(date +%T)"
