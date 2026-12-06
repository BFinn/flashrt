import csv, sys, re, collections
f = sys.argv[1]
lines = open(f).read().splitlines()
i = next(k for k, l in enumerate(lines) if l.startswith("Start"))
rows = list(csv.DictReader(lines[i:]))
k = [r for r in rows if r.get("Name") and not r["Name"].startswith("[CUDA")]
def short(n):
    n = re.sub(r"\(.*", "", n)
    n = n.replace("flashrt::qwen4exp::<unnamed>::", "").replace("flashrt::moe_ggml::<unnamed>::", "mg::").replace("flashrt::gemv::<unnamed>::", "gv::")
    return n[:60]
# token boundaries: argmax kernels
idx = [j for j, r in enumerate(k) if "argmax" in r["Name"]]
print("argmax count", len(idx))
toks = [(idx[j] + 1, idx[j + 1] + 1) for j in range(len(idx) - 1)]
# decode tokens: last 40
dec = toks[-40:]
per = [b - a for a, b in dec]
print("kernels per token", collections.Counter(per).most_common(3))
busy = []; span = []
for a, b in dec:
    s = [(int(r["Start (ns)"]), int(r["Duration (ns)"])) for r in k[a:b]]
    busy.append(sum(d for _, d in s)); span.append(s[-1][0] + s[-1][1] - s[0][0])
print("busy us %.1f span us %.1f" % (sum(busy) / len(busy) / 1e3, sum(span) / len(span) / 1e3))
a, b = dec[len(dec) // 2]
mode = sys.argv[2] if len(sys.argv) > 2 else "seq"
if mode == "seq":
    prev = None
    for r in k[a:b]:
        st = int(r["Start (ns)"]); d = int(r["Duration (ns)"])
        gap = (st - prev) if prev else 0
        prev = st + d
        print("%7.2f %6.2f  %s  %s" % (d / 1e3, gap / 1e3, r.get("GrdX", ""), short(r["Name"])))
if mode == "sum":
    agg = collections.defaultdict(lambda: [0, 0.0])
    gaps = 0.0; big = 0.0
    for a, b in dec:
        prev = None
        for r in k[a:b]:
            st = int(r["Start (ns)"]); d = int(r["Duration (ns)"])
            nm = short(r["Name"]) + " g" + r.get("GrdX", "")
            agg[nm][0] += 1; agg[nm][1] += d
            if prev is not None:
                g = st - prev
                if g > 50000: big += g
                else: gaps += max(g, 0)
            prev = st + d
    n = len(dec)
    print("gaps<50us per token %.1f us, big gaps %.1f us" % (gaps / n / 1e3, big / n / 1e3))
    for nm, (c, d) in sorted(agg.items(), key=lambda x: -x[1][1]):
        print("%6.1f us  %5.1f/tok  %s" % (d / n / 1e3, c / n, nm))
