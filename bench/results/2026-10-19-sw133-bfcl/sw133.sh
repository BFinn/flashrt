#!/bin/bash
# sw133: BFCL function calling, flashrt against llama.cpp on the same GGUF (bench/bfcl_eval.py:
# the single-turn categories at up to N items each (default 200, evenly spaced), greedy, thinking
# off, one request at a time, max 1024 tokens). flashrt-server as deployed (the MTP head, --spec 2:
# greedy argmax drafts are exact); llama-server as the reference (llama.cpp's CPU expert path,
# -ot exps=CPU, fp16 KV, no expert cache), both through the OpenAI chat API with the GGUF's
# template. take_gpu stops the live flashrt-server for the window and starts it again on exit.
set -u
N=${N:-200}
source $FLASHRT/bench/p0/lib.sh
M=$MODEL
D=$MODELS/mtp-Flash-Next-Q8_0-noembd.gguf
V=$FLASHRT/bench/reference/mtp-vocab-ranks.txt
S=$FLASHRT/server/target/release/flashrt-server; O=$BENCH/sw133; DATA=$BENCH/bfcl; mkdir -p $O
EV="python3 $FLASHRT/bench/bfcl_eval.py --data $DATA --max-per-cat $N"
$EV --fetch
echo "data: $(cat $DATA/BFCL_v4_*.json $DATA/possible_answer/*.json | sha256sum | cut -c1-16) (all files)"
echo "flashrt $(git -C $FLASHRT rev-parse --short HEAD); llama.cpp $(git -C $LLAMA_CPP rev-parse --short HEAD)$(git -C $LLAMA_CPP diff --quiet || echo ' (uncommitted changes)')"
ready() { for i in $(seq 600); do curl -sf $1 > /dev/null && return 0; sleep 2; done; echo "$1 not ready"; return 1; }
stop() { systemctl --user stop $1; for i in $(seq 60); do systemctl --user is-active --quiet $1 || return 0; sleep 1; done; }
take_gpu

# flashrt
step flashrt
systemd-run --user --unit=fr-server-sw133 --collect -p MemoryMax=56G -p KillMode=mixed bash -c "exec $S --model $M --port 8090 --engine $FR/flashrt-engine \
  --engine-arg $M --engine-arg --mtp --engine-arg $D --engine-arg --spec --engine-arg 2 --engine-arg --draft-vocab --engine-arg $V \
  --engine-arg --ctx --engine-arg 16384 > $O/flashrt-server.log 2>&1"
if ready http://127.0.0.1:8090/v1/models; then $EV --url http://127.0.0.1:8090 --out $O/flashrt.jsonl --label flashrt; fi
stop fr-server-sw133

# llama.cpp
step llama.cpp
wait_vram
cat > $O/llama.sh <<EOS
exec $LLAMA/llama-server -m $M --host 127.0.0.1 --port 8299 --no-warmup -ngl 99 -ot 'ffn_.*_exps=CPU' -fa on \
  -c 16384 -t 12 -tb 12 --jinja --parallel 1
EOS
systemd-run --user --unit=llama-sw133 --collect -p MemoryMax=56G -p MemorySwapMax=0 bash -c "bash $O/llama.sh > $O/llama-server.log 2>&1"
if ready http://127.0.0.1:8299/health; then $EV --url http://127.0.0.1:8299 --out $O/llama.jsonl --label llama.cpp; fi
stop llama-sw133

python3 $FLASHRT/bench/bfcl_eval.py --compare $O/flashrt.jsonl $O/llama.jsonl
echo ALLDONE
