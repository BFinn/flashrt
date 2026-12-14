#!/usr/bin/env python3
"""Calibration of the MTP head's confidence on verified drafts (sw154).

usage: calib_sum.py RUN.jsonl[.gz]...

Reads spec_replay.py runs made with FLASHRT_ROUND_LOG=1. For every verified draft j of every round,
the product of the head's top probabilities for drafts 1..j against whether the target kept drafts
1..j. Prints, per file, how often that happened in bins of 0.05 from 0.5 up (count in brackets).
Only verified drafts carry information, so a confident-prefix arm at threshold P shows bins below P
only for each round's first draft, which is always verified.
"""
import collections
import gzip
import json
import sys

for f in sys.argv[1:]:
    bins = collections.defaultdict(lambda: [0, 0])
    drafted = collections.Counter()
    rounds = 0
    for line in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
        r = json.loads(line)
        for e in (r.get("drafts") or {}).get("rounds") or []:
            d, v, a = int(e[0]), int(e[1]), int(e[2])
            tops = e[6:6 + d]
            c = 1.0
            rounds += 1
            drafted[d] += 1
            for j in range(1, v + 1):
                c *= tops[j - 1]
                k = min(int(c * 20), 19) / 20
                bins[k][0] += 1
                bins[k][1] += a >= j
    if not rounds:
        print(f, "no rounds (run without FLASHRT_ROUND_LOG=1?)")
        continue
    print(f, "rounds", rounds, "mean drafted %.2f" % (sum(k * n for k, n in drafted.items()) / rounds))
    print("  " + " ".join(f"{k:.2f}:{bins[k][1] / bins[k][0]:.2f}({bins[k][0]})" for k in sorted(bins) if k >= 0.5))
