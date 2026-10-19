#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BFCL's single-turn function-calling categories through an OpenAI-compatible chat endpoint, for
comparing engines on the same model.

  bfcl_eval.py --fetch --data DIR
  bfcl_eval.py --url http://127.0.0.1:8090 --data DIR --out flashrt.jsonl [--max-per-cat 200]
  bfcl_eval.py --compare A.jsonl B.jsonl

The data is the Berkeley Function Calling Leaderboard's (gorilla, Apache-2.0), fetched at a pinned
commit by --fetch: BFCL_v4_<category>.json and possible_answer/BFCL_v4_<category>.json. Each item
is one chat request with the item's messages and its functions as `tools`: greedy, thinking off
unless --thinking, one request at a time. Function names have '.' replaced by '_' (OpenAI tool
names allow neither dots nor spaces) and are mapped back. Schema types are converted to JSON
Schema's: dict -> object, float -> number, tuple -> array, and `any` loses its type.
--max-per-cat N takes N evenly spaced items of a larger category (the live categories are grouped
by source, so a prefix would not be representative).

Scoring (written for flashrt from the answer files' format, not BFCL's checker):
- irrelevance categories: right when the response has no tool call; live_relevance: right when it
  has one or more.
- others: the calls must match the answer's calls one to one (in any order). A call matches when
  the name is equal, every argument is one of the answer's parameters with a listed value, and
  every parameter the answer lists without "" (its mark for optional) is present. Values compare
  by the parameter's declared type: integer must be a JSON integer, number accepts an integer,
  boolean must be a boolean, strings compare lowercased without spaces and ,./-_*^ characters,
  arrays element by element, objects key by key with the answer's nested lists of values. A value
  also matches when it equals the answer's in value and JSON type, because a few answers disagree
  with their schema (a string for an array of floats, true for a string). A parameter whose list
  of values is empty (two live_simple items) is not checked: no value could match it.
A result line per item goes to --out with the verdict and the reason for a miss (items already
there are skipped, so a run resumes). --compare prints per-category and overall accuracy (pooled,
and the unweighted mean of categories) with 95% Wilson intervals, and the paired table with
McNemar's exact two-sided p-value.
"""
import argparse
import itertools
import json
import math
import os
import re
import sys
import time
import urllib.request

GORILLA = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
RAW = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{GORILLA}/berkeley-function-call-leaderboard/bfcl_eval/data"
CATEGORIES = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance", "live_simple",
              "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance", "live_relevance"]
NO_CALL = {"irrelevance", "live_irrelevance"}
SOME_CALL = {"live_relevance"}
TYPES = {"dict": "object", "float": "number", "tuple": "array"}


def fetch(d):
    os.makedirs(os.path.join(d, "possible_answer"), exist_ok=True)
    for c in CATEGORIES:
        names = [f"BFCL_v4_{c}.json"]
        if c not in NO_CALL | SOME_CALL:
            names.append(f"possible_answer/BFCL_v4_{c}.json")
        for n in names:
            p = os.path.join(d, n)
            if not os.path.exists(p):
                urllib.request.urlretrieve(f"{RAW}/{n}", p)
        print(f"{c}: {sum(1 for _ in open(os.path.join(d, names[0])))} items")


def load(d, c, cap):
    items = [json.loads(l) for l in open(os.path.join(d, f"BFCL_v4_{c}.json"))]
    p = os.path.join(d, f"possible_answer/BFCL_v4_{c}.json")
    if os.path.exists(p):
        ans = {r["id"]: r["ground_truth"] for r in map(json.loads, open(p))}
        for it in items:
            it["ground_truth"] = ans[it["id"]]
    if cap and len(items) > cap:
        items = [items[i * len(items) // cap] for i in range(cap)]
    return items


def schema(s):
    """BFCL's parameter schema as JSON Schema."""
    if isinstance(s, list):
        return [schema(x) for x in s]
    if not isinstance(s, dict):
        return s
    out = {}
    for k, v in s.items():
        if k == "type" and isinstance(v, str):
            if v == "any":
                continue
            out[k] = TYPES.get(v, v)
        elif k in ("properties",):
            out[k] = {pk: schema(pv) for pk, pv in v.items()}
        else:
            out[k] = schema(v)
    return out


def tool_name(n):
    return n.replace(".", "_").replace(" ", "_")


def norm(s):
    return re.sub(r"[ ,./\-_*^]", "", s).lower().replace('"', "'")


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def value_ok(v, a, s):
    """v (the model's) against one acceptable value a: by the declared schema s (BFCL types), or
    else equal in value and JSON type (some answers disagree with their schema: a string for an
    array of floats, true for a string)."""
    return typed_ok(v, a, s) or loose_ok(v, a)


def typed_ok(v, a, s):
    t = (s or {}).get("type")
    if t == "integer":
        return is_int(v) and is_int(a) and v == a
    if t == "float":
        return (is_int(v) or isinstance(v, float)) and not isinstance(a, bool) and isinstance(a, (int, float)) and float(v) == float(a)
    if t == "boolean":
        return isinstance(v, bool) and v == a
    if t == "string":
        return isinstance(v, str) and isinstance(a, str) and norm(v) == norm(a)
    if t in ("array", "tuple"):
        return (isinstance(v, list) and isinstance(a, list) and len(v) == len(a)
                and all(value_ok(x, y, (s or {}).get("items")) for x, y in zip(v, a)))
    if t == "dict":
        return isinstance(v, dict) and isinstance(a, dict) and params_ok(v, a, (s or {}).get("properties", {})) is None
    return loose_ok(v, a)


def loose_ok(v, a):
    """Untyped: equal value and JSON type, strings normalized, nested answer dicts by key."""
    if isinstance(a, dict):
        return isinstance(v, dict) and params_ok(v, a, {}) is None
    if isinstance(v, str) and isinstance(a, str):
        return norm(v) == norm(a)
    if isinstance(v, list) and isinstance(a, list):
        return len(v) == len(a) and all(loose_ok(x, y) for x, y in zip(v, a))
    return v == a and type(v) is type(a)


def params_ok(args, ans, props):
    """None when args matches the answer's {param: [acceptable values]}; else the reason."""
    ans = {k: acc if isinstance(acc, list) else [acc] for k, acc in ans.items()}  # one answer gives a bare value
    for k, v in args.items():
        if k not in ans:
            return f"unexpected parameter {k}"
        if ans[k] and not any(value_ok(v, a, props.get(k)) for a in ans[k] if a != ""):
            return f"{k}={json.dumps(v)[:80]} not in {json.dumps(ans[k])[:120]}"
    for k, acc in ans.items():
        if k not in args and acc and "" not in acc:
            return f"missing parameter {k}"
    return None


def call_ok(call, gt, docs):
    name, args = call
    (gname, gargs), = gt.items()
    if name != gname:
        return f"name {name} != {gname}"
    return params_ok(args, gargs, docs.get(gname, {}).get("parameters", {}).get("properties", {}))


def score(item, calls, cat):
    """(right, reason); calls is [(name, args)] or a string saying why they could not be read."""
    if isinstance(calls, str):
        return False, calls
    if cat in NO_CALL:
        return (not calls, "made a call" if calls else None)
    if cat in SOME_CALL:
        return bool(calls), None if calls else "no call"
    gt = item["ground_truth"]
    if len(calls) != len(gt):
        return False, f"{len(calls)} calls, answer has {len(gt)}"
    docs = {f["name"]: f for f in item["function"]}
    if len(gt) == 1:
        r = call_ok(calls[0], gt[0], docs)
        return r is None, r
    first = None
    for perm in itertools.permutations(range(len(gt))):
        for i, j in enumerate(perm):
            r = call_ok(calls[i], gt[j], docs)
            if r is not None:
                first = first or r
                break
        else:
            return True, None
    return False, first


def post(url, body, key, timeout):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=h)
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def run(a):
    key = open(a.key_file).read().strip() if a.key_file else None
    done = set()
    try:
        for l in open(a.out):
            done.add(json.loads(l)["id"])
    except FileNotFoundError:
        pass
    out = open(a.out, "a")
    for cat in a.categories.split(","):
        items = load(a.data, cat, a.max_per_cat)
        right = total = 0
        t_cat = time.time()
        for it in items:
            if it["id"] in done:
                continue
            names = {tool_name(f["name"]): f["name"] for f in it["function"]}
            tools = [{"type": "function", "function": {"name": tool_name(f["name"]), "description": f.get("description", ""),
                                                        "parameters": schema(f["parameters"])}} for f in it["function"]]
            body = {"model": "m", "messages": it["question"][0], "tools": tools, "temperature": 0,
                    "max_tokens": a.max_tokens, "chat_template_kwargs": {"enable_thinking": a.thinking}}
            t0 = time.time()
            try:
                r = post(a.url, body, key, a.timeout)
                err = None
            except urllib.error.HTTPError as e:
                r, err = None, f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"
            dt = time.time() - t0
            msg = (r or {}).get("choices", [{}])[0].get("message", {})
            raw = msg.get("tool_calls") or []
            calls = err
            if err is None:
                calls = []
                for c in raw:
                    f = c.get("function", {})
                    try:
                        args = json.loads(f.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        calls = f"arguments not JSON: {f.get('arguments', '')[:80]}"
                        break
                    calls.append((names.get(f.get("name"), f.get("name")), args))
            ok, why = score(it, calls, cat)
            rec = {"id": it["id"], "category": cat, "correct": ok, "reason": why,
                   "finish": (r or {}).get("choices", [{}])[0].get("finish_reason"),
                   "calls": [[n, x] for n, x in calls] if isinstance(calls, list) else None,
                   "content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
                   "completion_tokens": (r or {}).get("usage", {}).get("completion_tokens"),
                   "prompt_tokens": (r or {}).get("usage", {}).get("prompt_tokens"),
                   "seconds": round(dt, 3), "timings": (r or {}).get("timings")}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            right += ok
            total += 1
        if total:
            print(f"{a.label} {cat}: {right}/{total} right this run, {(time.time() - t_cat) / total:.1f} s per item", flush=True)
    print(f"{a.label}: done")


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
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(pa, pb):
    A = {r["id"]: r for r in map(json.loads, open(pa))}
    B = {r["id"]: r for r in map(json.loads, open(pb))}
    common = [i for i in A if i in B]
    cats = [c for c in CATEGORIES if any(A[i]["category"] == c for i in common)]
    print(f"{'category':24} {'n':>5} {'first':>7} {'second':>7}  first only / second only")
    means = {pa: [], pb: []}
    for c in cats:
        ids = [i for i in common if A[i]["category"] == c]
        ka, kb = sum(A[i]["correct"] for i in ids), sum(B[i]["correct"] for i in ids)
        means[pa].append(ka / len(ids))
        means[pb].append(kb / len(ids))
        ao = sum(A[i]["correct"] and not B[i]["correct"] for i in ids)
        bo = sum(B[i]["correct"] and not A[i]["correct"] for i in ids)
        print(f"{c:24} {len(ids):5} {100 * ka / len(ids):6.1f}% {100 * kb / len(ids):6.1f}%  {ao} / {bo}")
    for name, R in ((pa, A), (pb, B)):
        k = sum(R[i]["correct"] for i in common)
        lo, hi = wilson(k, len(common))
        cut = sum(R[i]["finish"] == "length" for i in common)
        secs = sum(R[i]["seconds"] for i in common)
        print(f"{name}: {k}/{len(common)} = {100 * k / len(common):.1f}% pooled (95% CI {100 * lo:.1f}-{100 * hi:.1f}), "
              f"{100 * sum(means[name]) / len(means[name]):.1f}% mean of categories; {cut} cut at max tokens; "
              f"{secs / len(common):.2f} s per item")
    both = sum(A[i]["correct"] and B[i]["correct"] for i in common)
    ao = sum(A[i]["correct"] and not B[i]["correct"] for i in common)
    bo = sum(B[i]["correct"] and not A[i]["correct"] for i in common)
    same = sum(A[i]["calls"] == B[i]["calls"] and A[i]["content"] == B[i]["content"] for i in common)
    print(f"paired over {len(common)}: both right {both}, first only {ao}, second only {bo}, neither {len(common) - both - ao - bo}; "
          f"McNemar exact p = {mcnemar(ao, bo):.3f}")
    print(f"identical responses (calls and text) {same} ({100 * same / len(common):.1f}%)")
    print("items right in one run only:", " ".join(f"{i}({'1st' if A[i]['correct'] else '2nd'})"
                                                     for i in common if A[i]["correct"] != B[i]["correct"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--data")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    ap.add_argument("--max-per-cat", type=int, default=200)
    ap.add_argument("--out")
    ap.add_argument("--label", default="run")
    ap.add_argument("--key-file")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    elif a.fetch:
        fetch(a.data)
    else:
        run(a)


if __name__ == "__main__":
    sys.exit(main())
