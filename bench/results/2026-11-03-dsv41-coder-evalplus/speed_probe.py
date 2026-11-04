#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prefill and decode speed through an OpenAI-compatible streaming chat endpoint.

  speed_probe.py --url http://127.0.0.1:8090 [--api-key-file F] --runs 3 --out speed.jsonl --label NAME

Per prompt size (short, ~4K, ~8K tokens of Python source as filler with a coding question after it), --runs
streamed requests: greedy, thinking off, --gen tokens (ignore_eos when the server takes it). Prefill rate is
prompt tokens over time to first content token; decode rate is (completion tokens - 1) over the time after
the first token. The server's own `timings`, when sent, are kept in the record.
"""
import argparse
import json
import time
import urllib.request

FILLER = open(__file__).read()   # a few hundred tokens of code, repeated to size


def prompt(target_tokens, tag):
    # the tag leads the prompt, so no run reuses another's cached prefix
    head = f"Request {tag}.\n\n"
    if target_tokens <= 0:
        return head + "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three asserts."
    reps = max(1, target_tokens // 900)
    body = "\n\n".join(f"# --- file {i} ---\n{FILLER}" for i in range(reps))
    return head + body + "\n\nExplain, step by step, what the code above does, then rewrite its main function to be shorter."


def stream(url, key, body, timeout):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=h)
    t0 = time.time()
    first = None
    usage = timings = None
    n_chunks = 0
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
            for c in ev.get("choices") or []:
                d = c.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    n_chunks += 1
                    if first is None:
                        first = time.time()
    t1 = time.time()
    return t0, first, t1, usage, timings, n_chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--api-key-file")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--sizes", default="0,4000,8000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="run")
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()
    key = open(a.api_key_file).read().strip() if a.api_key_file else None
    out = open(a.out, "a")
    for size in map(int, a.sizes.split(",")):
        for run in range(a.runs):
            body = {"model": "m", "messages": [{"role": "user", "content": prompt(size, f"{time.time_ns():x}")}], "temperature": 0,
                    "max_tokens": a.gen, "stream": True, "stream_options": {"include_usage": True},
                    "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
            t0, first, t1, usage, timings, n_chunks = stream(a.url, key, body, a.timeout)
            pt = (usage or {}).get("prompt_tokens")
            ct = (usage or {}).get("completion_tokens") or n_chunks
            ttft = (first - t0) if first else None
            dec = (ct - 1) / (t1 - first) if first and ct > 1 and t1 > first else None
            rec = {"label": a.label, "size": size, "run": run, "prompt_tokens": pt, "completion_tokens": ct,
                   "ttft_s": round(ttft, 3) if ttft else None, "prefill_tps": round(pt / ttft, 1) if pt and ttft else None,
                   "decode_tps": round(dec, 2) if dec else None, "total_s": round(t1 - t0, 2), "timings": timings,
                   "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"{a.label} size~{size} run {run}: prompt {pt} tok, ttft {rec['ttft_s']} s -> prefill {rec['prefill_tps']} tok/s; "
                  f"{ct} tok decode {rec['decode_tps']} tok/s", flush=True)


if __name__ == "__main__":
    main()
