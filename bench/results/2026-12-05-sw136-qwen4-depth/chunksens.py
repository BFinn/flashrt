#!/usr/bin/env python3
# chunksens.py ENGINE MODEL IDS_TXT N: first_top after a cold X[:N] in fresh engines with
# different --prefill-chunk values; KL of each against the first
import json, math, os, subprocess, sys
eng, model, idsf, N = sys.argv[1:5]
X = [int(t) for t in open(idsf).read().split()][:int(N)]
def cold(chunk):
    p = subprocess.Popen([eng, model, "--ctx", "8192", "--prefill-chunk", str(chunk)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, FLASHRT_TEST_HOOKS="1"))
    p.stdin.write(json.dumps({"op": "generate", "id": "a", "prompt": X, "max_new": 1, "debug_first_top": True,
                              "sampling": {"temperature": 0.0, "top_k": 20, "top_p": 1.0}, "stop_ids": []}) + "\n"); p.stdin.flush()
    while True:
        ev = json.loads(p.stdout.readline())
        if ev.get("ev") in ("done", "error"): break
    p.stdin.write(json.dumps({"op": "quit"}) + "\n"); p.stdin.flush(); p.wait()
    return ev
def kl(ref, ev):
    a = {t: l for t, l in ref["first_top"]}; b = {t: l for t, l in ev.get("first_top", [])}
    ks = [t for t in a if t in b]
    za = math.log(sum(math.exp(a[t]) for t in ks)); zb = math.log(sum(math.exp(b[t]) for t in ks))
    return sum(math.exp(a[t] - za) * ((a[t] - za) - (b[t] - zb)) for t in ks)
ref = None
for c in (2048, 1024, 512, 1000, 777):
    ev = cold(c)
    if "first_top" not in ev: print(c, ev); continue
    ref = ref or ev
    print(f"chunk {c}: top {ev['first_top'][:2]} KL vs chunk 2048 {kl(ref, ev):.5f}", flush=True)
