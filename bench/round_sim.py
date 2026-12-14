#!/usr/bin/env python3
"""Simulate per-round draft-length rules (sw153) from spec_replay.py runs with FLASHRT_ROUND_LOG=1.

usage: round_sim.py [--src LABEL] RUN.jsonl...

Each record's drafts.rounds holds one entry per round: [drafted, verified, kept, start ms, draft ms,
verify ms, top probability of each drafted step...]. The source arm (--src, default spec7) verified
every draft. Its rounds carry, per round, the head's probabilities and how many drafts the target
kept, so a rule that verifies a prefix of j drafts keeps min(kept, j). Teacher forcing makes "kept"
a property of the position, not of the rule. The simulation does not move the rounds' positions
(a shorter round shifts every later one); sw114 found this model within ~8% of measured runs.

Time per round, per corpus, from all runs: draft ms = d0 + d1 * drafted (least squares), verify ms by
verified count (mean over rounds), plus the per-round remainder (round start to next round start,
less draft and verify). Rules:
  fixed K      verify K drafts, draft K
  cum P        verify while the product of top probabilities stays >= P (at least 1); the engine's
               --spec-stop. "draft all": the engine as built (always drafts 7); "early stop": a chain
               that stops drafting at the first step below the threshold
  step P       the same with each step's own probability (sw114's rule)
  oracle       verify exactly kept + 1 drafts (at most 7), draft as many
Validation: each measured arm's tok/s next to the model's prediction for the same rule. Labels:
specK, cumNN (draft all), cumNNe (early stop); a leading "s" marks a sampled arm (simulate it from a
sampled source, --src sspec7).
"""
import argparse
import collections
import gzip
import json
import statistics
import sys


def load(paths):
    runs = collections.defaultdict(lambda: collections.defaultdict(list))   # label -> corpus -> [records]
    for p in paths:
        for line in (gzip.open(p, "rt") if p.endswith(".gz") else open(p)):
            r = json.loads(line)
            runs[r["label"]][r["corpus"]].append(r)
    return runs


def rounds_of(recs):
    out = []
    for r in recs:
        rs = (r.get("drafts") or {}).get("rounds") or []
        for i, e in enumerate(rs):
            nxt = rs[i + 1][3] if i + 1 < len(rs) else None
            out.append((e, None if nxt is None else nxt - e[3]))
    return out


def fit_costs(runs, corpus):
    xs, ys, ver, rest = [], [], collections.defaultdict(list), []
    for label, per in runs.items():
        for e, total in rounds_of(per.get(corpus, [])):
            kd, kv, _, _, md, mv = e[:6]
            xs.append(kd)
            ys.append(md)
            ver[kv].append(mv)
            if total is not None:
                rest.append(total - md - mv)
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    d1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 0.0
    d0 = my - d1 * mx
    vm = {k: statistics.mean(v) for k, v in ver.items()}
    # verify counts never measured: a line through the measured ones
    ks = sorted(vm)
    if len(ks) >= 2:
        b = (vm[ks[-1]] - vm[ks[0]]) / (ks[-1] - ks[0])
        for k in range(1, 8):
            if k not in vm:
                ref = min(ks, key=lambda q: abs(q - k))
                vm[k] = vm[ref] + b * (k - ref)
    return d0, d1, vm, statistics.mean(rest) if rest else 0.0


def simulate(src_rounds, costs, rule):
    d0, d1, vm, rest = costs
    tok = ms = 0.0
    for e, _ in src_rounds:
        kd, kv, a = int(e[0]), int(e[1]), int(e[2])
        tops = e[6:6 + kd]
        nd, nv = rule(tops, a, kd)
        tok += min(a, nv) + 1
        ms += rest + d0 + d1 * nd + vm[nv]
    return 1000.0 * tok / ms, tok / len(src_rounds)


def cum_rule(p, early):
    def f(tops, a, kd):
        c, j = tops[0], 1
        while j < kd:
            c *= tops[j]
            if c < p:
                break
            j += 1
        return (min(j + 1, kd) if early else kd), j
    return f


def step_rule(p, early):
    def f(tops, a, kd):
        j = 1
        while j < kd and tops[j] >= p:
            j += 1
        return (min(j + 1, kd) if early else kd), j
    return f


def main():
    ap = argparse.ArgumentParser(description="Simulate per-round draft-length rules (sw153).")
    ap.add_argument("--src", default="spec7")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    runs = load(a.files)
    if a.src not in runs:
        sys.exit(f"no runs labelled {a.src}")
    grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    for corpus in sorted(runs[a.src]):
        costs = fit_costs(runs, corpus)
        src = rounds_of(runs[a.src][corpus])
        d0, d1, vm, rest = costs
        print(f"=== {corpus}: {len(src)} source rounds; draft ms = {d0:.2f} + {d1:.2f} K; verify ms by K: "
              + " ".join(f"{k}:{vm[k]:.1f}" for k in sorted(vm)) + f"; other {rest:.2f} ms/round")
        rows = []
        for k in range(1, 8):
            rows.append((f"fixed {k}", *simulate(src, costs, lambda t, a_, kd, k=k: (k, k))))
        for p in grid:
            rows.append((f"cum {p:.2f} draft all", *simulate(src, costs, cum_rule(p, False))))
            rows.append((f"cum {p:.2f} early stop", *simulate(src, costs, cum_rule(p, True))))
        for p in grid:
            rows.append((f"step {p:.2f} early stop", *simulate(src, costs, step_rule(p, True))))
        rows.append(("oracle", *simulate(src, costs, lambda t, a_, kd: (min(a_ + 1, kd), min(a_ + 1, kd)))))
        best_fixed = max(r[1] for r in rows if r[0].startswith("fixed"))
        for name, tps, tpr in rows:
            mark = " <" if tps == max(r[1] for r in rows if r[0] != "oracle") else ""
            print(f"  {name:<22} {tps:7.1f} tok/s  {tpr:5.2f} tok/round  {100 * (tps / best_fixed - 1):+6.1f}% vs best fixed{mark}")
        # validation: measured arms against the model's prediction for their rule
        print("  measured vs model:")
        for label, per in sorted(runs.items()):
            recs = per.get(corpus)
            if not recs:
                continue
            tokens = sum(r["generated"] for r in recs)
            meas = 1000.0 * tokens / sum(r["decode_ms"] for r in recs)
            rule = None
            base = label[1:] if label.startswith("s") and not label.startswith("spec") else label   # s...: a sampled arm
            if base.startswith("spec"):
                k = int("".join(ch for ch in base if ch.isdigit()))
                rule = lambda t, a_, kd, k=k: (k, k)
            elif base.startswith("cum"):   # cumNN: draft all (sw153's build); cumNNe: the early-stopping chain
                rule = cum_rule(int("".join(ch for ch in base if ch.isdigit())) / 100.0, base.endswith("e"))
            pred = f"{simulate(src, costs, rule)[0]:7.1f}" if rule else "      -"
            print(f"    {label:<10} measured {meas:7.1f}  model {pred}  ({len(recs)} records)")


if __name__ == "__main__":
    main()
