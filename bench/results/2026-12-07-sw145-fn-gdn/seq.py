# sw140: one decode token's kernel sequence (start, end relative to the token's first kernel; the
# frontier's advance) from an nsys cuda_gpu_trace csv. usage: seq.py trace.csv [token index] [max lines]
import csv, sys, re
lines = open(sys.argv[1]).read().splitlines(); i = next(k for k, l in enumerate(lines) if l.startswith("Start"))
rows = [r for r in csv.DictReader(lines[i:]) if r.get("Name") and not r["Name"].startswith("[CUDA")]
rows.sort(key=lambda r: int(r["Start (ns)"]))
idx = [j for j, r in enumerate(rows) if "k_embed_q3k" in r["Name"]]
t = int(sys.argv[2]) if len(sys.argv) > 2 else len(idx) // 2
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 120
a, b = idx[t], idx[t + 1]
t0 = int(rows[a]["Start (ns)"]); end = None
def short(n):
    n = re.sub(r"\(.*", "", n)
    return n.replace("flashrt::qwen4exp::<unnamed>::", "").replace("flashrt::moe_ggml::<unnamed>::", "mg::")[:44]
print("   start     end   adv  name")
for r in rows[a:b][:mx]:
    st = int(r["Start (ns)"]); e = st + int(r["Duration (ns)"])
    adv = e - (end if end is not None else st)
    print("%8.2f %8.2f %5.2f  %s g%s" % ((st - t0) / 1e3, (e - t0) / 1e3, adv / 1e3, short(r["Name"]), r["GrdX"]))
    end = max(end or 0, e)
