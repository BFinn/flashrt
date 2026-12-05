#!/usr/bin/env python3
# repro3.py ENGINE MODEL IDS_JSON L1 L2 [engine args]: request 1 = w9 32K prompt's first L1 ids,
# request 2 = its first L2 ids (extends request 1's prompt); prints each done/error event
import json, os, shlex, subprocess, sys
eng, model, ids, L1, L2 = sys.argv[1:6]
extra = sys.argv[6:]
full = json.load(open(ids))[1]["ids"]
p = subprocess.Popen(shlex.split(os.environ.get("WRAP", "")) + [eng, model] + extra, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
for i, L in enumerate((int(L1), int(L2))):
    p.stdin.write(json.dumps({"op": "generate", "id": f"r{i}", "prompt": full[:L], "max_new": 16,
                              "sampling": {"temperature": 0.0, "top_k": 20, "top_p": 1.0}, "stop_ids": []}) + "\n")
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line: print(L1, L2, "engine exited"); sys.exit(1)
        try: ev = json.loads(line)
        except ValueError: continue
        if ev.get("ev") in ("done", "error"):
            print(L1, L2, i, ev.get("ev"), ev.get("msg", ""), ev.get("prompt_ms", ""), flush=True); break
p.stdin.write(json.dumps({"op": "quit"}) + "\n"); p.stdin.flush(); p.wait()
