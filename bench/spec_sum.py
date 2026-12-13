#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tables for a draft-depth study (sw149) from bench/spec_replay.py output files.

  spec_sum.py FILE.jsonl [FILE.jsonl ...] [--base spec2] [--md]

Each file is one run of one arm (its lines carry the arm's label). Prints, per corpus:

1. Measured: per arm, the tok/s of every run (file) and their mean, tokens per round, ms per round,
   expert-cache misses per generated token and the hit rate (deeper windows route more distinct
   experts), and the difference from --base in percent (from the means). The spread between runs of the
   same arm is the bar a difference has to clear.
2. Depth curve: from the arm with the deepest drafts (its `drafts.kept` histogram), P(L >= j), the
   share of rounds that would keep at least j drafts, and the tokens per round that K drafts would
   give, 1 + sum over j <= K of P(L >= j). Rounds start at slightly different positions at another
   depth, so this predicts the other arms; it does not replace measuring them.
3. Predicted tok/s for every K, from that curve and a straight line through the measured arms'
   ms per round against K (needs two or more depths), next to the measured tok/s.

--md prints Markdown tables for the README. Standard library only.
"""
import argparse
import gzip
import json
import statistics
import sys


def load(paths):
    runs = []   # (label, file, {corpus: totals})
    for path in paths:
        per = {}
        label = None
        with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                label = r["label"]
                s = per.setdefault(r["corpus"], {"tokens": 0, "decode_ms": 0.0, "kept": [], "hits": 0, "misses": 0, "adaptive": False})
                s["tokens"] += r["generated"] or 0
                c = r.get("cache") or {}
                s["hits"] += c.get("hits") or 0
                s["misses"] += c.get("misses") or 0
                s["decode_ms"] += r["decode_ms"] or 0.0
                k = (r.get("drafts") or {}).get("kept") or []
                if (r.get("drafts") or {}).get("depth"):   # adaptive depth (sw151): rounds of mixed depth
                    s["adaptive"] = True
                if len(s["kept"]) < len(k):
                    s["kept"] += [0] * (len(k) - len(s["kept"]))
                for i, c in enumerate(k):
                    s["kept"][i] += c
        if label is None:
            sys.exit(f"{path}: no lines")
        runs.append((label, path, per))
    return runs


def depth(kept):
    return len(kept) - 1 if kept else 0   # K: the histogram has K + 1 entries


def fit_line(points):
    """Least squares y = a + b x over (x, y) points; None with fewer than two distinct x."""
    xs = {x for x, _ in points}
    if len(xs) < 2:
        return None
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    b = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)
    return my - b * mx, b


def table(headers, rows, md):
    if md:
        print("| " + " | ".join(headers) + " |")
        print("|" + "|".join("---" if i == 0 else "---:" for i in range(len(headers))) + "|")
        for r in rows:
            print("| " + " | ".join(str(c) for c in r) + " |")
    else:
        w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h)) for i, h in enumerate(headers)]
        print("  ".join(str(h).ljust(w[i]) if i == 0 else str(h).rjust(w[i]) for i, h in enumerate(headers)))
        for r in rows:
            print("  ".join(str(c).ljust(w[i]) if i == 0 else str(c).rjust(w[i]) for i, c in enumerate(r)))
    print()


def main():
    ap = argparse.ArgumentParser(description="Tables for a draft-depth study (sw149) from spec_replay.py output.")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--base", default="spec2", help="the arm the others are compared with")
    ap.add_argument("--md", action="store_true")
    a = ap.parse_args()
    runs = load(a.files)
    corpora = sorted({c for _, _, per in runs for c in per})
    labels = list(dict.fromkeys(label for label, _, _ in runs))

    for corpus in corpora:
        print(f"## {corpus}\n" if a.md else f"=== {corpus}")
        arms = {}
        for label in labels:
            rs = [per[corpus] for lb, _, per in runs if lb == label and corpus in per]
            if not rs:
                continue
            tps = [s["tokens"] / max(s["decode_ms"] / 1000, 1e-9) for s in rs]
            kept = [sum(c) for c in zip(*[s["kept"] for s in rs])] if all(s["kept"] for s in rs) else []
            rounds = sum(kept)
            tokens = sum(s["tokens"] for s in rs)
            dms = sum(s["decode_ms"] for s in rs)
            hits, misses = sum(s["hits"] for s in rs), sum(s["misses"] for s in rs)
            adaptive = any(s["adaptive"] for s in rs)
            arms[label] = {"tps": tps, "mean": statistics.mean(tps), "kept": kept, "K": depth(kept), "adaptive": adaptive,
                           "tpr": sum((i + 1) * c for i, c in enumerate(kept)) / rounds if rounds else None,
                           "ms_round": dms / rounds if rounds else (dms / tokens if tokens else None),
                           "mpt": misses / tokens if tokens else None,
                           "hit": hits / (hits + misses) if hits + misses else None}
        base = arms.get(a.base)
        rows = []
        for label, m in arms.items():
            vs = f"{100 * (m['mean'] / base['mean'] - 1):+.1f}%" if base and label != a.base else ""
            rows.append([label, f"1-{m['K']}" if m["adaptive"] else m["K"], " / ".join(f"{t:.1f}" for t in m["tps"]), f"{m['mean']:.1f}",
                         f"{m['tpr']:.3f}" if m["tpr"] else "", f"{m['ms_round']:.2f}" if m["ms_round"] else "",
                         f"{m['mpt']:.1f}" if m["mpt"] is not None else "", f"{100 * m['hit']:.1f}" if m["hit"] is not None else "", vs])
        print("Measured:" if not a.md else "Measured:\n")
        table(["arm", "K", "tok/s per run", "mean", "tokens/round", "ms/round", "misses/token", "hit %", f"vs {a.base}"], rows, a.md)

        # the depth curve and the cost line come from fixed-depth arms only: an adaptive arm's
        # histogram mixes rounds of different depths
        fixed = {lb: m for lb, m in arms.items() if not m["adaptive"]}
        deepest = max((m for m in fixed.values() if m["kept"]), key=lambda m: m["K"], default=None)
        if not deepest:
            continue
        kept, K = deepest["kept"], deepest["K"]
        n = sum(kept)
        ge = [sum(kept[j:]) / n for j in range(K + 1)]   # ge[j] = P(L >= j)
        tpr = [1 + sum(ge[1:k + 1]) for k in range(K + 1)]
        line = fit_line([(m["K"], m["ms_round"]) for m in fixed.values() if m["K"] > 0 and m["ms_round"]])
        rows = []
        for k in range(1, K + 1):
            measured = next((m for m in fixed.values() if m["K"] == k), None)
            pred = f"{1000 * tpr[k] / (line[0] + line[1] * k):.1f}" if line else ""
            rows.append([k, f"{ge[k]:.3f}", f"{tpr[k]:.3f}", pred,
                         f"{measured['tpr']:.3f}" if measured and measured["tpr"] else "",
                         f"{measured['mean']:.1f}" if measured else ""])
        print(f"Depth curve from the K = {K} arm ({n} rounds)" + (f"; ms/round = {line[0]:.2f} + {line[1]:.2f} K" if line else "")
              + (":\n" if a.md else ":"))
        table(["K", "P(L >= K)", "tokens/round (pred.)", "tok/s (pred.)", "tokens/round (meas.)", "tok/s (meas.)"], rows, a.md)


if __name__ == "__main__":
    main()
