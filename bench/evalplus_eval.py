#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HumanEval+ / MBPP+ (EvalPlus) through an OpenAI-compatible chat endpoint, for comparing models or engines.

  evalplus_eval.py --url http://127.0.0.1:8082 --dataset humaneval --out A.jsonl [--api-key-file F]
  evalplus_eval.py --score A.jsonl --dataset humaneval      # runs evalplus.evaluate, writes A.scores.json
  evalplus_eval.py --compare A.jsonl B.jsonl                # needs both .scores.json files

Generation: one chat request per task, greedy (temperature 0), thinking off (chat_template_kwargs
enable_thinking = false and reasoning_effort "none"), --max-tokens per answer, one request at a time,
with EvalPlus's own instruction prompt. The code is taken from the response with evalplus.sanitize.
A line per task goes to --out (items already there are skipped, so a run resumes), with the
server's `timings` when it sends them.
Scoring runs EvalPlus's evaluator on the solutions (it executes model-written code on this machine)
and keeps, per task, whether the base tests and the plus tests passed.
--compare prints base and plus pass@1 with 95% Wilson intervals and the paired table on plus tests:
tasks passed in one run only, with McNemar's exact two-sided p-value.
Requires: pip install evalplus.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

PROMPT = ("Please provide a self-contained Python script that solves the following problem in a markdown code block:\n"
          "```\n{p}\n```\n")


def tasks(dataset):
    if dataset == "humaneval":
        from evalplus.data import get_human_eval_plus
        return get_human_eval_plus()
    from evalplus.data import get_mbpp_plus
    return get_mbpp_plus()


def post(url, body, timeout, key):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=h)
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def run(a):
    from evalplus.sanitize import sanitize
    key = open(a.api_key_file).read().strip() if a.api_key_file else None
    items = list(tasks(a.dataset).items())[: a.n]
    done = set()
    try:
        for l in open(a.out):
            done.add(json.loads(l)["task_id"])
    except FileNotFoundError:
        pass
    out = open(a.out, "a")
    total = 0
    t_all = time.time()
    for i, (tid, t) in enumerate(items):
        if tid in done:
            continue
        body = {"model": "m", "messages": [{"role": "user", "content": PROMPT.format(p=t["prompt"].strip())}],
                "temperature": 0, "max_tokens": a.max_tokens, "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.time()
        r = post(a.url, body, a.timeout, key)
        dt = time.time() - t0
        msg = r["choices"][0]["message"]
        text = msg.get("content") or ""
        rec = {"task_id": tid, "solution": sanitize(text, t["entry_point"]), "finish": r["choices"][0].get("finish_reason"),
               "completion_tokens": r.get("usage", {}).get("completion_tokens"), "prompt_tokens": r.get("usage", {}).get("prompt_tokens"),
               "seconds": round(dt, 3), "content": text, "reasoning": msg.get("reasoning_content") or "", "timings": r.get("timings")}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        total += 1
        if total % 10 == 0:
            print(f"{a.label} {i + 1}/{len(items)}: {(time.time() - t_all) / total:.1f} s per task", flush=True)
    print(f"{a.label}: done, {total} tasks this run")


def score(path, dataset):
    recs = {r["task_id"]: r for r in map(json.loads, open(path))}
    with tempfile.TemporaryDirectory() as d:
        s = os.path.join(d, "samples.jsonl")
        with open(s, "w") as f:      # the evaluator wants every task: the ones not run get an empty solution, dropped below
            for tid in tasks(dataset):
                f.write(json.dumps({"task_id": tid, "solution": recs[tid]["solution"] if tid in recs else ""}) + "\n")
        subprocess.run([sys.executable, "-m", "evalplus.evaluate", "--dataset", dataset, "--samples", s], check=True)
        res = json.load(open(os.path.join(d, "samples_eval_results.json")))
    per = {}
    for tid, lst in res["eval"].items():
        if tid not in recs:
            continue
        e = lst[0]
        per[tid] = {"base": e["base_status"] == "pass", "plus": e["base_status"] == "pass" and e["plus_status"] == "pass"}
    json.dump({"dataset": dataset, "tasks": per}, open(path.rsplit(".", 1)[0] + ".scores.json", "w"), indent=1)
    b = sum(v["base"] for v in per.values())
    p = sum(v["plus"] for v in per.values())
    print(f"{path}: base {b}/{len(per)} = {100 * b / len(per):.1f}%, plus {p}/{len(per)} = {100 * p / len(per):.1f}%")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(pa, pb):
    S = [json.load(open(p.rsplit(".", 1)[0] + ".scores.json"))["tasks"] for p in (pa, pb)]
    R = [{r["task_id"]: r for r in map(json.loads, open(p))} for p in (pa, pb)]
    common = sorted(set(S[0]) & set(S[1]))
    n = len(common)
    for name, s, r in zip((pa, pb), S, R):
        line = []
        for k in ("base", "plus"):
            c = sum(s[t][k] for t in common)
            lo, hi = wilson(c, n)
            line.append(f"{k} {c}/{n} = {100 * c / n:.1f}% ({100 * lo:.1f}-{100 * hi:.1f})")
        cut = sum(r[t]["finish"] == "length" for t in common if t in r)
        toks = [r[t]["completion_tokens"] for t in common if t in r and r[t]["completion_tokens"]]
        print(f"{name}: {'; '.join(line)}; {cut} cut at max tokens; mean {sum(toks) / max(1, len(toks)):.0f} tokens")
    A, B = S
    both = sum(A[t]["plus"] and B[t]["plus"] for t in common)
    a_only = [t for t in common if A[t]["plus"] and not B[t]["plus"]]
    b_only = [t for t in common if B[t]["plus"] and not A[t]["plus"]]
    print(f"paired on plus tests over {n}: both {both}, first only {len(a_only)}, second only {len(b_only)}, "
          f"neither {n - both - len(a_only) - len(b_only)}; McNemar exact p = {mcnemar(len(a_only), len(b_only)):.3f}")
    print("first only:", " ".join(a_only))
    print("second only:", " ".join(b_only))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--dataset", choices=["humaneval", "mbpp"], default="humaneval")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out")
    ap.add_argument("--label", default="run")
    ap.add_argument("--api-key-file")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--score")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    elif a.score:
        score(a.score, a.dataset)
    else:
        run(a)


if __name__ == "__main__":
    sys.exit(main())
