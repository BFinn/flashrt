#!/usr/bin/env python3
# fastbatch.py ENGINE MODEL IDS_TXT [engine args]: the state after X[:2048] reached three ways in one
# engine (FLASHRT_TEST_HOOKS=1): (a) cold, first request; (b) after X[:EXT] ran first, the rest as a
# short extension (fast-path batches, < chunk_min new tokens); (c) X[:N] for N = 2048 + 1..8 as
# extensions token by token. Prints each run's first_top against (a)'s.
import json, math, os, subprocess, sys
eng, model, idsf = sys.argv[1:4]
X = [int(t) for t in open(idsf).read().split()][:4096]
p = subprocess.Popen([eng, model] + sys.argv[4:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                     env=dict(os.environ, FLASHRT_TEST_HOOKS="1"))
def run(rid, prompt, top=True):
    p.stdin.write(json.dumps({"op": "generate", "id": rid, "prompt": prompt, "max_new": 1, "debug_first_top": top,
                              "sampling": {"temperature": 0.0, "top_k": 20, "top_p": 1.0}, "stop_ids": []}) + "\n"); p.stdin.flush()
    while True:
        ev = json.loads(p.stdout.readline())
        if ev.get("ev") in ("done", "error"): return ev
def kl(ref, ev):
    a = {t: l for t, l in ref["first_top"]}; b = {t: l for t, l in ev.get("first_top", [])}
    ks = [t for t in a if t in b]
    if not ks: return float("nan")
    za = math.log(sum(math.exp(a[t]) for t in ks)); zb = math.log(sum(math.exp(b[t]) for t in ks))
    return sum(math.exp(a[t] - za) * ((a[t] - za) - (b[t] - zb)) for t in ks)
ref = run("a", X[:2048])
print("a cold reused", ref.get("reused"), "top", ref["first_top"][0])
for ext in (2040, 2000, 1900, 1800):
    run(f"u{ext}", list(reversed(X[:300])), False)   # unrelated, so the next runs cold
    run(f"p{ext}", X[:ext], False)
    ev = run(f"b{ext}", X[:2048])
    print(f"b ext from {ext}: reused {ev.get('reused')} top {ev['first_top'][0]} KL {kl(ref, ev):.5f}", flush=True)
run("u", list(reversed(X[:300])), False)
ev = run("c", X[:2048])
print(f"a again cold: reused {ev.get('reused')} top {ev['first_top'][0]} KL {kl(ref, ev):.5f}")
p.stdin.write(json.dumps({"op": "quit"}) + "\n"); p.stdin.flush(); p.wait()
