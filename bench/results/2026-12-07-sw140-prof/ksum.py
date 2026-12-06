# sw140: per-kernel time from an nsys cuda_gpu_trace csv (the decode capture), per generated token.
# usage: ksum.py trace.csv n_tokens [top]
import csv, sys, re, collections
lines = open(sys.argv[1]).read().splitlines()
i = next(k for k, l in enumerate(lines) if l.startswith("Start"))
rows = [r for r in csv.DictReader(lines[i:]) if r.get("Name") and not r["Name"].startswith("[CUDA")]
ntok = float(sys.argv[2]); top = int(sys.argv[3]) if len(sys.argv) > 3 else 40
def short(n):
    n = re.sub(r"\(.*", "", n)
    for a, b in (("flashrt::qwen4exp::<unnamed>::", ""), ("flashrt::moe_ggml::<unnamed>::", "mg::"), ("flashrt::gemv::<unnamed>::", "gv::"),
                 ("flashrt::", ""), ("<unnamed>::", "")):
        n = n.replace(a, b)
    return n[:58]
agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
busy = 0; end = None; gaps = 0.0; neg = 0.0; big = 0.0
rows.sort(key=lambda r: int(r["Start (ns)"]))
t0 = int(rows[0]["Start (ns)"]); tN = 0
for r in rows:
    st = int(r["Start (ns)"]); d = int(r["Duration (ns)"])
    key = short(r["Name"]) + " g" + r.get("GrdX", "")
    agg[key][0] += 1
    agg[key][1] += d
    # the frontier's advance: how much later the last kernel end is because of this one (gaps < 50 us included)
    adv = (st + d) - max(end if end is not None else st, st if (end is None or st - end > 50000) else end)
    agg[key][2] += max(adv, 0)
    busy += d
    if end is not None:
        g = st - end
        if g > 50000: big += g
        elif g >= 0: gaps += g
        else: neg += -g
    end = max(end or 0, st + d); tN = max(tN, st + d)
print("kernels %d (%.0f/token); span %.1f us/token, kernel time %.1f, gaps<50us %.1f, gaps>=50us %.1f, overlap %.1f" %
      (len(rows), len(rows) / ntok, (tN - t0) / ntok / 1e3, busy / ntok / 1e3, gaps / ntok / 1e3, big / ntok / 1e3, neg / ntok / 1e3))
print("  advance  (per call)   duration  calls/tok  kernel   [advance: how far the last kernel end moves; sums to the span less big gaps]")
tot = sum(v[2] for v in agg.values())
print("  sum of advances %.1f us/token" % (tot / ntok / 1e3))
for nm, (c, d, a) in sorted(agg.items(), key=lambda x: -x[1][2])[:top]:
    print("%7.1f us %7.2f    %7.1f us  %6.2f  %s" % (a / ntok / 1e3, a / c / 1e3, d / ntok / 1e3, c / ntok, nm))
