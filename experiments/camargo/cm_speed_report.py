"""Tests C1, C2 of PREREGISTRATION_16 -> speed_report.txt, speed_verdicts.json"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
import cm_analyze as A
R = [json.load(open(f"speed_eval/s{s}.json")) for s in range(1, 11)]
out = []
def p(*a):
    out.append(" ".join(str(x) for x in a)); print(out[-1])
def v(g, m, k="r2"): return np.array([r[m][g][k] for r in R])
p("n training windows per split:", [r["n_train"] for r in R])
p("held-out fast n (orig, new):", R[0]["canon_wp1"]["orig_fast"]["n"], R[0]["canon_wp1"]["new_fast"]["n"])
V = {}
for coh in ("new", "orig"):
    p(f"\n=== {coh} subjects (mean of 10 splits) ===")
    for sp in ("fast", "slow"):
        g = f"{coh}_{sp}"
        for m in ("canon_wp1", "w0", "pca_win"):
            p(f"  {g:10s} {m:10s} R2 {v(g,m).mean():.3f}  sMAE {v(g,m,'mae_pct').mean():.2f}% cycle")
        d = v(g, "canon_wp1") - v(g, "w0"); dm = -(v(g, "canon_wp1", "mae_pct") - v(g, "w0", "mae_pct"))
        p(f"  {g:10s} gain R2 {d.mean():+.4f} (positive in {int((d>0).sum())}/10)  sMAE gain {dm.mean():+.3f} pp")
    gf = v(f"{coh}_fast", "canon_wp1") - v(f"{coh}_fast", "w0")
    gs = v(f"{coh}_slow", "canon_wp1") - v(f"{coh}_slow", "w0")
    c1 = A.contrast(gf, np.zeros(10)); c2 = A.contrast(gf, gs)
    adj = A.holm([c1[3], c2[3]])
    s1 = adj[0] < .05 and c1[1] > 0
    s2 = c2[1] > -0.02
    p(f"  C1 gain(fast)>0: {c1[0]:+.4f} CI[{c1[1]:+.4f},{c1[2]:+.4f}] p={c1[3]:.3g} holm={adj[0]:.3g} -> {'SUPPORTED' if s1 else 'not supported'}")
    p(f"  C2 gain(fast)-gain(slow) = {c2[0]:+.4f} CI[{c2[1]:+.4f},{c2[2]:+.4f}] (non-inferior if lower > -0.02) -> {'SUPPORTED' if s2 else 'not supported'}")
    V[coh] = dict(C1=bool(s1), C2=bool(s2), gain_fast=c1[0], gain_slow=float(gs.mean()), diff=c2[0], ci=[c2[1], c2[2]])
open("speed_report.txt", "w").write("\n".join(out)); json.dump(V, open("speed_verdicts.json", "w"), indent=1)
