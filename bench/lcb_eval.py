#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""LiveCodeBench code generation (release v6's new problems, test6.jsonl: 175 problems, 2025-01 to
2025-04) through an OpenAI-compatible chat endpoint, thinking on; scored with LiveCodeBench's own
runner.

  lcb_eval.py --url http://127.0.0.1:8082 --data test6.jsonl --out A.jsonl [--api-key-file F]
  lcb_eval.py --score A.jsonl --data test6.jsonl --lcb DIR      # DIR: a LiveCodeBench checkout

Generation: LiveCodeBench's generic prompt (lcb_runner/prompts/code_generation.py:
SYSTEM_MESSAGE_GENERIC as the system message, get_generic_question_template_answer as the user
message, copied below), thinking on, Qwen's thinking-mode sampling (temperature 1.0, top_p 0.95,
top_k 20, min_p 0), --max-tokens (32768), one request at a time. The code is LiveCodeBench's
extract_code for chat models: between the last two ``` lines of the response's content.
Scoring: lcb_runner.evaluation.compute_code_generation_metrics.codegen_metrics (public and private
tests, 6 s per test, executed on this machine), pass@1 overall and by difficulty.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct "
          "Python program that matches the specification and passes all tests.")
WITH_STARTER = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
WITHOUT_STARTER = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample "
                   "inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the "
                   "inputs, runs the algorithm and writes output to STDOUT.")


def prompt(p):
    s = f"### Question:\n{p['question_content']}\n\n"
    if p["starter_code"]:
        s += f"### Format: {WITH_STARTER}\n```python\n{p['starter_code']}\n```\n\n"
    else:
        s += f"### Format: {WITHOUT_STARTER}\n```python\n# YOUR CODE HERE\n```\n\n"
    return s + "### Answer: (use the provided format with backticks)\n\n"


def extract_code(text):
    lines = text.split("\n")
    idx = [i for i, l in enumerate(lines) if "```" in l]
    return "\n".join(lines[idx[-2] + 1: idx[-1]]) if len(idx) >= 2 else ""


def run(a):
    key = open(a.api_key_file).read().strip() if a.api_key_file else None
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["question_id"] for l in open(a.out)}
    probs = [json.loads(l) for l in open(a.data)]
    with open(a.out, "a") as o:
        for p in probs:
            if p["question_id"] in done:
                continue
            body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(p)}],
                    "max_tokens": a.max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 1,
                    "chat_template_kwargs": {"enable_thinking": True}}
            req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
            t = time.time()
            with urllib.request.urlopen(req, timeout=7200) as r:
                resp = json.loads(r.read())
            c = resp["choices"][0]
            content = c["message"].get("content") or ""
            rec = {"question_id": p["question_id"], "difficulty": p["difficulty"], "platform": p["platform"],
                   "finish": c.get("finish_reason"), "completion_tokens": resp.get("usage", {}).get("completion_tokens"),
                   "seconds": round(time.time() - t, 2), "code": extract_code(content), "content": content}
            o.write(json.dumps(rec) + "\n")
            o.flush()
            print(f"{p['question_id']} ({p['difficulty']}): {rec['completion_tokens']} tokens in {rec['seconds']:.0f} s, "
                  f"finish {rec['finish']}, code {len(rec['code'])} chars", flush=True)


def score(a):
    sys.path.insert(0, a.lcb)
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
    from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
    gens = {}
    for l in open(a.score):
        r = json.loads(l)
        gens[r["question_id"]] = r
    probs = [json.loads(l) for l in open(a.data)]
    probs = [p for p in probs if p["question_id"] in gens]
    objs = [CodeGenerationProblem(**p) for p in probs]
    samples = [o.get_evaluation_sample() for o in objs]
    generations = [[gens[p["question_id"]]["code"]] for p in probs]
    metrics, results, _ = codegen_metrics(samples, generations, k_list=[1], num_process_evaluate=a.workers, timeout=6)
    passed = {}
    for i, p in enumerate(probs):
        r = results[i][0]
        passed[p["question_id"]] = bool(len(r) > 0 and all(x is True or x == 1 for x in r))
    out = os.path.splitext(a.score)[0] + ".scores.json"
    json.dump(passed, open(out, "w"))
    by = {}
    for p in probs:
        by.setdefault(p["difficulty"], []).append(passed[p["question_id"]])
    n = len(probs)
    print(f"{a.score}: pass@1 {100 * sum(passed.values()) / n:.2f}% ({sum(passed.values())}/{n}); lcb_runner pass@1 {metrics['pass@1']:.2f}")
    for d in ("easy", "medium", "hard"):
        if d in by:
            print(f"  {d}: {100 * sum(by[d]) / len(by[d]):.1f}% ({sum(by[d])}/{len(by[d])})")
    toks = [gens[p["question_id"]]["completion_tokens"] or 0 for p in probs]
    cut = sum(gens[p["question_id"]]["finish"] == "length" for p in probs)
    print(f"  completion tokens mean {sum(toks) / n:.0f}, cut at max_tokens {cut}, no code {sum(not gens[p['question_id']]['code'] for p in probs)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--api-key-file")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--score")
    ap.add_argument("--lcb", default="LiveCodeBench")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.score:
        score(a)
    elif a.url and a.out:
        run(a)
    else:
        ap.error("--score, or --url with --out")


if __name__ == "__main__":
    sys.exit(main())
