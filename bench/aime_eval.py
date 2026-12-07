#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""AIME 2025 (I and II, 30 problems) through an OpenAI-compatible chat endpoint, thinking on.

  aime_eval.py --fetch --data DIR
  aime_eval.py --url http://127.0.0.1:8082 --data DIR --out A.jsonl [--samples 4] [--api-key-file F]
  aime_eval.py --score A.jsonl [B.jsonl ...]
  aime_eval.py --url ... --data DIR --rerun-cut A.jsonl --out B.jsonl --max-tokens 131072

The problems come from opencompass/AIME2025 on Hugging Face (aime2025-I.jsonl, aime2025-II.jsonl:
question, answer), fetched by --fetch. Each request: the problem, then "Please reason step by step,
and put your final answer within \\boxed{}." (the prompt Qwen's card uses for its boxed-answer
evals), thinking on, the card's thinking-mode sampling (temperature 1.0, top_p 0.95, top_k 20,
min_p 0), --max-tokens (default 32768), one request at a time, sample s with seed s. The answer is
the last \\boxed{...} of the response's content (the reasoning excluded), compared as an integer.
--temperature changes the reasoning's temperature; --answer-temperature T sends flashrt-server's
answer_temperature (phase-aware sampling: T from the token after </think> on).
A response cut at --max-tokens counts as wrong. A line per (problem, sample) goes to --out; lines
already there are skipped, so a run resumes.
--rerun-cut A.jsonl: only the (problem, sample)s that A has cut at max_tokens, again with the same
seed, to --out (a larger --max-tokens). --score with several files: a later file's line replaces an
earlier one's for the same (problem, sample).
--score: avg@N (mean accuracy over all samples, the usual "AIME25" figure), pass@N (a problem
solved by any sample), per-problem counts, completion tokens and decode rate.
Standard library only.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

SRC = "https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/{}"
FILES = ["aime2025-I.jsonl", "aime2025-II.jsonl"]
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def fetch(d):
    os.makedirs(d, exist_ok=True)
    for f in FILES:
        with urllib.request.urlopen(SRC.format(f), timeout=60) as r, open(os.path.join(d, f), "wb") as o:
            o.write(r.read())
    print("fetched", len(problems(d)), "problems into", d)


def problems(d):
    out = []
    for f in FILES:
        for i, line in enumerate(open(os.path.join(d, f))):
            if line.strip():
                j = json.loads(line)
                out.append({"id": f"{f.split('.')[0]}-{i + 1}", "question": j["question"], "answer": str(as_int(str(j["answer"])))})
    return out


def boxed(text):
    """The content of the last \\boxed{...} (balanced braces), or None."""
    k = text.rfind("\\boxed")
    while k >= 0:
        i = text.find("{", k)
        if i < 0:
            return None
        depth, j = 0, i
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    return text[i + 1:j]
            j += 1
        k = text.rfind("\\boxed", 0, k)
    return None


def as_int(s):
    if s is None:
        return None
    s = re.sub(r"\\(text|mathrm|textbf)\{([^}]*)\}", r"\2", s)
    s = re.sub(r"\^\{?\\circ\}?|°|\\degree", "", s)   # 336^\circ (one gold answer is written so)
    s = s.replace("$", "").replace(",", "").replace("\\!", "").strip()
    m = re.fullmatch(r"0*(\d+)(?:\.0+)?", s)
    return int(m.group(1)) if m else None


def run(a):
    key = open(a.api_key_file).read().strip() if a.api_key_file else None
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            j = json.loads(line)
            done.add((j["id"], j["sample"]))
    ps = problems(a.data)
    only = None
    if a.rerun_cut:
        only = {(j["id"], j["sample"]) for j in map(json.loads, open(a.rerun_cut)) if j["finish"] == "length"}
    with open(a.out, "a") as o:
        for s in range(a.samples):
            for p in ps:
                if (p["id"], s) in done or (only is not None and (p["id"], s) not in only):
                    continue
                body = {"messages": [{"role": "user", "content": p["question"] + SUFFIX}], "max_tokens": a.max_tokens,
                        "temperature": a.temperature, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": s + 1,
                        "chat_template_kwargs": {"enable_thinking": True}}
                if a.answer_temperature is not None:
                    body["answer_temperature"] = a.answer_temperature
                req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
                t = time.time()
                with urllib.request.urlopen(req, timeout=7200) as r:
                    resp = json.loads(r.read())
                sec = time.time() - t
                c = resp["choices"][0]
                content = c["message"].get("content") or ""
                got = as_int(boxed(content))
                rec = {"id": p["id"], "sample": s, "answer": p["answer"], "got": got, "right": got is not None and str(got) == p["answer"],
                       "finish": c.get("finish_reason"), "completion_tokens": resp.get("usage", {}).get("completion_tokens"),
                       "prompt_tokens": resp.get("usage", {}).get("prompt_tokens"), "seconds": round(sec, 2),
                       "content": content, "reasoning_chars": len(c["message"].get("reasoning_content") or ""),
                       "timings": resp.get("timings")}
                o.write(json.dumps(rec) + "\n")
                o.flush()
                print(f"{p['id']} s{s}: {'right' if rec['right'] else 'wrong'} (got {got}, gold {p['answer']}), "
                      f"{rec['completion_tokens']} tokens in {sec:.0f} s, finish {rec['finish']}", flush=True)


def score(paths):
    last = {}
    for f in paths:
        for line in open(f):
            j = json.loads(line)
            last[(j["id"], j["sample"])] = j
    rows = list(last.values())
    path = " + ".join(paths)
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r)
    n = min(len(v) for v in by.values())
    rows = [r for v in by.values() for r in sorted(v, key=lambda r: r["sample"])[:n]]
    acc = sum(r["right"] for r in rows) / len(rows)
    solved = sum(any(r["right"] for r in v[:n]) for v in by.values())
    toks = [r["completion_tokens"] or 0 for r in rows]
    secs = [r["seconds"] for r in rows]
    cut = sum(r["finish"] == "length" for r in rows)
    print(f"{path}: {len(by)} problems x {n} samples")
    print(f"  avg@{n} {100 * acc:.2f}%  ({sum(r['right'] for r in rows)}/{len(rows)}), pass@{n} {solved}/{len(by)}")
    print(f"  completion tokens: mean {sum(toks) / len(toks):.0f}, max {max(toks)}; cut at max_tokens: {cut}")
    print(f"  {sum(toks)} tokens in {sum(secs) / 3600:.2f} h: {sum(toks) / sum(secs):.1f} tok/s over whole requests")
    miss = [k for k, v in by.items() if not all(r["right"] for r in v[:n])]
    for k in miss:
        v = sorted(by[k], key=lambda r: r["sample"])[:n]
        print(f"  {k}: {sum(r['right'] for r in v)}/{n} (gold {v[0]['answer']}, got {[r['got'] for r in v]})")
    return {"problems": len(by), "samples": n, "avg": acc, "pass": solved}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--data", default="aime2025")
    ap.add_argument("--url")
    ap.add_argument("--api-key-file")
    ap.add_argument("--out")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--answer-temperature", type=float)
    ap.add_argument("--score", nargs="+")
    ap.add_argument("--rerun-cut")
    a = ap.parse_args()
    if a.fetch:
        fetch(a.data)
    elif a.score:
        score(a.score)
    elif a.url and a.out:
        run(a)
    else:
        ap.error("--fetch, --score, or --url with --out")


if __name__ == "__main__":
    sys.exit(main())
