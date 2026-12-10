#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replays recorded server requests through flashrt-engine, for speculative-decoding studies (sw149).

  spec_replay.py ENGINE MODEL --corpus NAME=DIR [--corpus NAME=DIR ...] --label ARM --out FILE.jsonl
                 [--limit N] [--warmup N] [--no-force | --sampled SEED [--temp T --top-p P --top-k K]]
                 -- [engine args, e.g. --mtp D --spec K --draft-vocab R]

A corpus is a directory of `flashrt-server --trace-dir` files (trace-*.jsonl, read in name order,
lines in order). Each line's `prompt.ids` is sent as a generate op with `max_new` = the length of
its `output.ids`, in the order recorded, so prefix reuse works as it did in the recording. Lines
without ids (traces older than sw149), without output, or whose client went away are skipped and
counted.

Modes:
  default      teacher forcing (`force` = the recorded output ids), greedy, argmax drafts: every
               arm decodes the same tokens, so arms are paired however the numerics differ. The
               replay checks that the engine emitted exactly the forced ids and stops on a mismatch.
  --no-force   greedy without forcing; reports where each request first leaves the recording
               (`match`: the length of the common prefix). For checking greedy identity only.
  --sampled S  the sampling given by --temp/--top-p/--top-k with seed S, no forcing (sampled
               drafts; tokens differ between arms, so compare means over 6+ windows: CLAUDE.md).

Writes one JSON line per request to --out: label, corpus, index, the trace's id, prompt tokens,
reused, prompt_ms, generated, decode_ms, finish, drafts (proposed, accepted, kept), cache, match.
--warmup N replays the first N requests of the first corpus first, unrecorded (graph captures,
first-use allocations). Ends with a per-corpus summary on stdout. Standard library only.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

GREEDY = {"temperature": 0.0, "top_k": 20, "top_p": 1.0}


def load_corpus(path):
    """The replayable requests of a trace directory, and the count of skipped lines by reason."""
    reqs, skipped = [], {}
    files = sorted(glob.glob(os.path.join(path, "trace-*.jsonl"))) if os.path.isdir(path) else [path]
    if not files:
        sys.exit(f"no trace files in {path}")
    for f in files:
        with open(f) as fh:
            for n, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                t = json.loads(line)
                p = (t.get("prompt") or {}).get("ids")
                o = (t.get("output") or {}).get("ids")
                why = ("no ids (trace older than sw149)" if p is None or o is None else
                       "no output" if not o else
                       "client went away" if t.get("client_gone") else None)
                if why:
                    skipped[why] = skipped.get(why, 0) + 1
                    continue
                reqs.append({"trace_id": t.get("id"), "where": f"{os.path.basename(f)}:{n}", "prompt": p, "output": o})
    return reqs, skipped


class Engine:
    def __init__(self, cmd, log):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        assert self.p.stdin is not None and self.p.stdout is not None
        self.stdin, self.stdout = self.p.stdin, self.p.stdout
        self.n = 0

    def read(self):
        line = self.stdout.readline()
        if not line:
            sys.exit(f"the engine exited (status {self.p.wait()})")
        return json.loads(line)

    def generate(self, op):
        """Sends a generate op; returns (token ids, the done or error event)."""
        self.n += 1
        rid = f"r{self.n}"
        self.stdin.write(json.dumps(dict(op, op="generate", id=rid)) + "\n")
        self.stdin.flush()
        toks = []
        while True:
            ev = self.read()
            if ev.get("id") not in (None, rid):
                continue
            kind = ev.get("ev")
            if kind == "token":
                toks.append(ev["tok"])
            elif kind in ("done", "error"):
                return toks, ev

    def quit(self):
        self.stdin.write(json.dumps({"op": "quit"}) + "\n")
        self.stdin.flush()
        return self.p.wait(timeout=120)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def op_for(req, a):
    op = {"prompt": req["prompt"], "max_new": len(req["output"]), "stop_ids": []}
    if a.sampled is not None:
        op["sampling"] = {"temperature": a.temp, "top_p": a.top_p, "top_k": a.top_k, "seed": a.sampled}
    else:
        op["sampling"] = GREEDY
        if not a.no_force:
            op["force"] = req["output"]
    return op


def summarize(rows):
    """Per-corpus totals: requests, tokens, decode s, tok/s, tokens per round, drafts kept."""
    out = {}
    for r in rows:
        s = out.setdefault(r["corpus"], {"requests": 0, "tokens": 0, "decode_ms": 0.0, "proposed": 0, "accepted": 0, "kept": []})
        s["requests"] += 1
        s["tokens"] += r["generated"]
        s["decode_ms"] += r["decode_ms"]
        d = r.get("drafts") or {}
        s["proposed"] += d.get("proposed", 0)
        s["accepted"] += d.get("accepted", 0)
        k = d.get("kept") or []
        if len(s["kept"]) < len(k):
            s["kept"] += [0] * (len(k) - len(s["kept"]))
        for i, c in enumerate(k):
            s["kept"][i] += c
    for s in out.values():
        s["tok_s"] = s["tokens"] / max(s["decode_ms"] / 1000, 1e-9)
        rounds = sum(s["kept"])
        s["tokens_per_round"] = sum((i + 1) * c for i, c in enumerate(s["kept"])) / rounds if rounds else None
    return out


def main():
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description="Replays recorded server requests through flashrt-engine (sw149).")
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--corpus", action="append", required=True, help="NAME=DIR (a --trace-dir directory or one trace file)")
    ap.add_argument("--label", required=True, help="the arm's name in the output lines, e.g. spec3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="at most N requests per corpus (0: all)")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--no-force", action="store_true")
    ap.add_argument("--sampled", type=int, metavar="SEED")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--engine-log", help="the engine's stderr (default: this process's)")
    a = ap.parse_args(argv[:cut])
    extra = argv[cut + 1:]
    if a.sampled is not None and a.no_force:
        ap.error("--sampled already runs without forcing")
    forced = a.sampled is None and not a.no_force

    corpora = []
    for c in a.corpus:
        name, _, path = c.partition("=")
        if not name or not path:
            ap.error(f"--corpus wants NAME=DIR, got {c!r}")
        reqs, skipped = load_corpus(path)
        if a.limit:
            reqs = reqs[:a.limit]
        print(f"corpus {name}: {len(reqs)} requests, {sum(len(r['output']) for r in reqs)} output tokens"
              + (f"; skipped {skipped}" if skipped else ""))
        corpora.append((name, reqs))

    log = open(a.engine_log, "a") if a.engine_log else None
    t0 = time.time()
    eng = Engine([a.engine, a.model] + extra, log)
    ready = eng.read()
    print(f"engine ready after {time.time() - t0:.1f} s: {ready}")
    mode = "forced" if forced else "sampled" if a.sampled is not None else "greedy"

    for req in corpora[0][1][:a.warmup]:
        eng.generate(op_for(req, a))

    rows, failed = [], False
    with open(a.out, "w") as out:
        for name, reqs in corpora:
            for i, req in enumerate(reqs):
                toks, ev = eng.generate(op_for(req, a))
                if ev.get("ev") == "error":
                    sys.exit(f"{name} #{i} ({req['where']}): engine error: {ev.get('msg')}")
                match = common_prefix(toks, req["output"])
                row = {"label": a.label, "mode": mode, "corpus": name, "index": i, "trace_id": req["trace_id"],
                       "prompt_tokens": ev.get("prompt_tokens"), "reused": ev.get("reused"), "prompt_ms": ev.get("prompt_ms"),
                       "generated": ev.get("generated"), "decode_ms": ev.get("decode_ms"), "finish": ev.get("finish"),
                       "drafts": ev.get("drafts"), "cache": ev.get("cache"), "match": match}
                out.write(json.dumps(row) + "\n")
                out.flush()
                rows.append(row)
                if forced and (match != len(req["output"]) or len(toks) != len(req["output"])):
                    print(f"FAIL {name} #{i} ({req['where']}): forced {len(req['output'])} ids, the engine emitted "
                          f"{len(toks)}, the first {match} as forced")
                    failed = True
                    break
            if failed:
                break
    status = eng.quit()

    print(f"\n{a.label} ({mode}), engine args: {' '.join(extra)}")
    print(f"{'corpus':<12} {'requests':>8} {'tokens':>8} {'decode s':>9} {'tok/s':>8} {'tok/round':>9}  drafts kept per round")
    for name, s in summarize(rows).items():
        tpr = f"{s['tokens_per_round']:.3f}" if s["tokens_per_round"] else "-"
        print(f"{name:<12} {s['requests']:>8} {s['tokens']:>8} {s['decode_ms'] / 1000:>9.2f} {s['tok_s']:>8.1f} {tpr:>9}  {s['kept']}")
    if not forced and a.sampled is None:
        same = sum(r["match"] == r["generated"] for r in rows)
        print(f"greedy identity: {same} of {len(rows)} requests match the recording")
    if status != 0:
        print(f"the engine exited with status {status}")
    sys.exit(1 if failed or status != 0 else 0)


if __name__ == "__main__":
    main()
