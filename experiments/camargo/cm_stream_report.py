"""Pre-registered tests of PREREGISTRATION_13 (+ Addendum A) from stream_eval/s*.json -> stream_report.txt, stream_verdicts.json"""
import json, sys
import numpy as np
from scipy import stats
sys.path.insert(0, ".")
import cm_analyze as A

R = [json.load(open(f"stream_eval/s{s}.json")) for s in range(1, 11)]
lat = json.load(open("stream_eval/latency.json"))
L = []
def p(*a):
    L.append(" ".join(str(x) for x in a)); print(L[-1])

def get(g, est, b, key="r2"):
    return np.array([r[g][est][b][key] if r[g][est].get(b) else np.nan for r in R], float)

def noninf(a, b, margin=0.02):
    """a >= b - margin: mean, CI, one-sided paired t p-value for H1: mean(a-b) > -margin."""
    d = a - b
    m, lo, hi, _ = A.contrast(a, b)
    t = stats.ttest_1samp(d + margin, 0.0, alternative="greater")
    return m, lo, hi, float(t.pvalue)

p("S1 max |streaming - forward| per split:", [f"{r['s1_max_diff']:.1e}" for r in R], "-> pass:", all(r["s1_max_diff"] <= 1e-5 for r in R))
tests = []
for g, gl in (("new", "NEW SUBJECTS (primary)"), ("orig", "ORIGINAL TEST SUBJECTS (secondary)")):
    p(f"\n=== {gl}: R^2 and median circular error (% of cycle), mean over 10 splits ===")
    for est in ("rt_stream", "w0_stream", "rt_reset", "frame", "framediff"):
        row = []
        for b in ("all", "b60", "b300", "b600"):
            r2 = get(g, est, b); me = get(g, est, b, "med_err")
            row.append(f"{b}: R2 {np.nanmean(r2):.3f} err {np.nanmean(me):.2f}")
        p(f"{est:10s} " + " | ".join(row))
    p("frames per bin (split 1):", {b: R[0][g]["rt_stream"][b]["n"] for b in ("all", "b60", "b300", "b600")})
    fam = []
    def add(name, res, kind):
        fam.append((name, res, kind))
    rt = lambda b: get(g, "rt_stream", b)
    add("S2a b300 >= b60 - .02", noninf(rt("b300"), rt("b60")), "ni")
    add("S2a b600 >= b60 - .02", noninf(rt("b600"), rt("b60")), "ni")
    cold = [r["cold_" + g] for r in R]
    c30 = np.array([c["c30"]["cold"] if c and c.get("c30") else np.nan for c in cold])
    k30 = np.array([c["c30"]["carried"] if c and c.get("c30") else np.nan for c in cold])
    add("S2b cold(30-59) >= carried - .02", noninf(c30, k30), "ni")
    add("S3 rt_stream > w0_stream", A.contrast(rt("all"), get(g, "w0_stream", "all")), "sup")
    add("S4 rt_stream > framediff", A.contrast(rt("all"), get(g, "framediff", "all")), "sup")
    add("S4 rt_stream > frame", A.contrast(rt("all"), get(g, "frame", "all")), "sup")
    # S5 on the same frames: rt_stream vs rt_reset are both evaluated on t%5==0 frames in 'all'
    add("S5 rt_stream >= rt_reset - .02", noninf(rt("all"), get(g, "rt_reset", "all")), "ni")
    ps = [r[1][3] if r[2] == "sup" else r[1][3] for r in fam]
    adj = A.holm(ps)
    p(f"\nHolm family ({g}):")
    verdict = {}
    for (name, (m, lo, hi, pv), kind), a in zip(fam, adj):
        ok = (a < 0.05) and (lo > -0.02 if kind == "ni" else lo > 0)  # superiority is directional: lo > 0 only
        p(f"  {name:36s} d={m:+.4f} CI[{lo:+.4f},{hi:+.4f}] p={pv:.4g} holm={a:.4g} -> {'SUPPORTED' if ok else 'not supported'}")
        verdict[name] = dict(d=m, lo=lo, hi=hi, p=pv, holm=float(a), supported=bool(ok))
    tests.append((g, verdict))
    p("cold-start detail (mean over splits): " + "; ".join(
        f"{b}: cold {np.nanmean([c[b]['cold'] for c in cold if c and c.get(b)]):.3f} carried {np.nanmean([c[b]['carried'] for c in cold if c and c.get(b)]):.3f}"
        for b in ("c2", "c30", "c60")))
    st = [r["new_streamtrained"]["all"]["r2"] for r in R if g == "new"]
if True:
    st = {b: np.mean([r["new_streamtrained"][b]["r2"] for r in R]) for b in ("all", "b60", "b300", "b600")}
    p("\nSensitivity (new subjects), stream-trained readout R^2:", {k: round(v, 3) for k, v in st.items()})
p("\nS6 latency:", lat, "-> mean < 1 ms:", lat["step_mean_ms"] < 1.0)
open("stream_report.txt", "w").write("\n".join(L))
json.dump({"S1": all(r["s1_max_diff"] <= 1e-5 for r in R), "tests": dict(tests), "latency": lat}, open("stream_verdicts.json", "w"), indent=1)
