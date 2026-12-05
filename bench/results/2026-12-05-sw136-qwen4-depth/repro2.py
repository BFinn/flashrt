#!/usr/bin/env python3
# two requests to flashrt-engine: w9's 1K prompt, then its 32K prompt (extends it)
import json, subprocess, sys
eng, model, ids = sys.argv[1:4]
extra = sys.argv[4:]
d = json.load(open(ids))
import os, shlex
p = subprocess.Popen(shlex.split(os.environ.get("WRAP", "")) + [eng, model] + extra, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
for i, item in enumerate(d[:2]):
    p.stdin.write(json.dumps({"op": "generate", "id": f"r{i}", "prompt": item["ids"], "max_new": 16,
                              "sampling": {"temperature": 0.0, "top_k": 20, "top_p": 1.0}, "stop_ids": []}) + "\n")
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line: print("engine exited"); sys.exit(1)
        try:
            ev = json.loads(line)
        except ValueError:
            print("NONJSON", line.rstrip(), flush=True); continue
        if ev.get("ev") in ("done", "error"):
            print(i, {k: v for k, v in ev.items() if k != "tokens"}); break
p.stdin.write(json.dumps({"op": "quit"}) + "\n"); p.stdin.flush(); p.wait()
