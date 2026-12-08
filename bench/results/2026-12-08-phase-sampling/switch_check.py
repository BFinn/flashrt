#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checks flashrt-server's answer_temperature (phase-aware sampling) against a running server.

  switch_check.py --url http://127.0.0.1:8090 [--q4-aime q4-aime.jsonl --aime-data DIR]

1. Greedy reasoning (temperature 0), thinking on, twice without answer_temperature: the same text
   (the engine is deterministic in one process; the other checks rely on it).
2. answer_temperature 0: the same reasoning and answer as 1.
3. answer_temperature 1.5, seeds 1-4: the same reasoning as 1 (tokens before and including
   </think> are drawn greedily), and an answer that differs from the greedy one for some seed (the
   tokens after </think> are sampled).
4. temperature 1.0, seeds 1 and 2, with and without answer_temperature 0: the same reasoning
   (with MTP, verify windows keep nothing past </think>, so the tokens before it are drawn exactly
   as without the switch).
5. Thinking off: answer_temperature is ignored (same output as without it).
6. (--q4-aime) Without answer_temperature, AIME problems I-1 and I-2 with seed 1 against the
   deployed build's responses in q4-aime.jsonl: informational (a different process and build).
Exits non-zero if a check of 1-5 fails. Standard library only.
"""
import argparse
import json
import sys
import urllib.request

PROMPT = "Write a four-line poem about a lighthouse in winter."
FAILED = []


def chat(url, prompt, thinking=True, max_tokens=6000, **kw):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "chat_template_kwargs": {"enable_thinking": thinking}, **kw}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        m = json.loads(r.read())
    c = m["choices"][0]
    return {"reasoning": c["message"].get("reasoning_content") or "", "content": c["message"].get("content") or "",
            "finish": c.get("finish_reason"), "tokens": m.get("usage", {}).get("completion_tokens")}


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def short(s, n=70):
    s = s.replace("\n", " / ")
    return s if len(s) <= n else s[:n] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--q4-aime")
    ap.add_argument("--aime-data")
    a = ap.parse_args()
    u = a.url

    g1 = chat(u, PROMPT, temperature=0, seed=1)
    g2 = chat(u, PROMPT, temperature=0, seed=2)
    print(f"greedy: {g1['tokens']} tokens, finish {g1['finish']}, reasoning {len(g1['reasoning'])} chars, answer {short(g1['content'])!r}")
    check("1 greedy is deterministic", g1 == g2)
    check("1 greedy finished with an answer", g1["finish"] == "stop" and g1["content"] != "")

    z = chat(u, PROMPT, temperature=0, seed=1, answer_temperature=0)
    check("2 answer_temperature 0 = greedy", z == g1)

    differs = 0
    for s in range(1, 5):
        h = chat(u, PROMPT, temperature=0, seed=s, answer_temperature=1.5)
        same_r = h["reasoning"] == g1["reasoning"]
        check(f"3 seed {s}: reasoning as greedy", same_r, f"answer {short(h['content'])!r}")
        differs += h["content"] != g1["content"]
    check("3 the answer is sampled (differs from greedy for some seed)", differs > 0, f"{differs} of 4 differ")

    for s in (1, 2):
        p = chat(u, PROMPT, temperature=1.0, seed=s)
        q = chat(u, PROMPT, temperature=1.0, seed=s, answer_temperature=0)
        check(f"4 temperature 1.0 seed {s}: reasoning the same with answer_temperature 0", p["reasoning"] == q["reasoning"],
              f"{p['tokens']} / {q['tokens']} tokens; answers {'equal' if p['content'] == q['content'] else 'differ'}")

    n1 = chat(u, PROMPT, thinking=False, temperature=0.7, seed=3)
    n2 = chat(u, PROMPT, thinking=False, temperature=0.7, seed=3, answer_temperature=0)
    check("5 thinking off: answer_temperature ignored", n1 == n2 and n1["reasoning"] == "")

    if a.q4_aime and a.aime_data:
        ref = {(j["id"], j["sample"]): j for j in map(json.loads, open(a.q4_aime))}
        qs = {}
        for f in ("aime2025-I.jsonl",):
            for i, line in enumerate(open(f"{a.aime_data}/{f}")):
                if line.strip():
                    qs[f"aime2025-I-{i + 1}"] = json.loads(line)["question"]
        for pid in ("aime2025-I-1", "aime2025-I-2"):
            r = chat(u, qs[pid] + "\nPlease reason step by step, and put your final answer within \\boxed{}.", max_tokens=131072,
                     temperature=1.0, seed=1)
            o = ref[(pid, 0)]
            print(f"6 {pid} seed 1 against the deployed build: content {'identical' if r['content'] == o['content'] else 'differs'}, "
                  f"tokens {r['tokens']} / {o['completion_tokens']}, reasoning chars {len(r['reasoning'])} / {o['reasoning_chars']}", flush=True)

    print("ALL PASS" if not FAILED else f"FAILED: {', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
