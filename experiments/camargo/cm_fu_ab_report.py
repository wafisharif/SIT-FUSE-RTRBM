"""Gates + pre-registered tests of PREREGISTRATION_16 parts A and B -> fu_ab_report.txt, fu_ab_verdicts.json"""
import json, sys
import numpy as np
from scipy import stats
sys.path.insert(0, ".")
import cm_analyze as A

LS = [1, 2, 3, 5, 8, 12, 17, 23, 30]
R = [json.load(open(f"fu_ab/s{s}.json")) for s in range(1, 11)]
H21 = json.load(open("h21.json")); T15 = [json.load(open(f"table15/s{s}.json")) for s in range(1, 11)]
L_ = []
def p(*a):
    L_.append(" ".join(str(x) for x in a)); print(L_[-1])

# ---- gates
g_o = max(abs(r["A"]["orig"][m]["readA"]["30"]["r2"] - H21[str(r["seed"])]["emb"][m + ":last"]["all_r2"]) for r in R for m in ("canon_wp1", "w0"))
g_n = max(abs(r["A"]["new"][m]["readA"]["30"]["r2"] - t["new_pooled"][m]["r2"]) for r, t in zip(R, T15) for m in ("canon_wp1", "w0"))
g_m = max(abs(r["A"]["new"][m]["readA"]["30"]["mae_pct"] - t["new_pooled"][m]["mae_deg"] / 3.6) for r, t in zip(R, T15) for m in ("canon_wp1", "w0"))
inv = max(r["w0_invariance"] for r in R)
p("GATES: L=30 vs h21.json (original) max |dR2| = %.1e; L=30 vs table15 (new, steady windows) max |dR2| = %.1e, max |d sMAE| = %.1e pp; w0 feature invariance to L: max |diff| = %.1e" % (g_o, g_n, g_m, inv))
gate = g_o < 1e-6 and g_n < 1e-6 and g_m < 1e-5 and inv < 1e-5
p("GATE", "PASSED" if gate else "FAILED")

def arr(g, m, rd, L, k="r2"):
    return np.array([r["A"][g][m][rd][str(L)][k] for r in R])

def gain(g, rd, L, k="r2"):
    sign = 1 if k == "r2" else -1
    return sign * (arr(g, "canon_wp1", rd, L, k) - arr(g, "w0", rd, L, k))

V = {}
for g, gl in (("new", "NEW SUBJECTS (primary)"), ("orig", "ORIGINAL TEST SUBJECTS")):
    p(f"\n=== A. history length / reset, {gl} (mean of 10 splits) ===")
    p("L (frames since reset)          " + "  ".join(f"{L:6d}" for L in LS))
    for rd, nm in (("readA", "readout A (trained on full history)"), ("readB", "readout B (retrained per L)")):
        p(f"{nm}")
        p("  R2 canon_wp1                  " + "  ".join(f"{arr(g,'canon_wp1',rd,L).mean():6.3f}" for L in LS))
        p("  R2 w0                         " + "  ".join(f"{arr(g,'w0',rd,L).mean():6.3f}" for L in LS))
        p("  gain R2                       " + "  ".join(f"{gain(g,rd,L).mean():+6.3f}" for L in LS))
        p("  sMAE gain (pp of cycle)       " + "  ".join(f"{gain(g,rd,L,'mae_pct').mean():+6.2f}" for L in LS))
    for rd, tag in (("readA", "A"), ("readB", "A3")):
        d = gain(g, rd, 30) - gain(g, rd, 1)
        c1 = A.contrast(gain(g, rd, 30), gain(g, rd, 1))
        rho = np.array([stats.spearmanr(LS, [gain(g, rd, L)[i] for L in LS])[0] for i in range(10)])
        t = stats.ttest_1samp(rho, 0.0)
        c2 = (float(rho.mean()), float(np.percentile(rho, 2.5)), float(np.percentile(rho, 97.5)), float(t.pvalue))
        adj = A.holm([c1[3], c2[3]])
        ok1 = adj[0] < 0.05 and c1[1] > 0
        ok2 = adj[1] < 0.05 and t.statistic > 0
        p(f"  [{tag}] 1: Gain(30) - Gain(1) = {c1[0]:+.4f} CI[{c1[1]:+.4f},{c1[2]:+.4f}] p={c1[3]:.3g} holm={adj[0]:.3g} -> {'SUPPORTED' if ok1 else 'not supported'};   Gain(1) = {gain(g,rd,1).mean():+.4f}")
        p(f"  [{tag}] 2: mean per-split Spearman(L, Gain) = {c2[0]:+.3f} p={c2[3]:.3g} holm={adj[1]:.3g} -> {'SUPPORTED' if ok2 else 'not supported'}")
        V[f"A_{tag}_{g}"] = dict(reset_removes=bool(ok1), returns=bool(ok2), d=c1[0], lo=c1[1], hi=c1[2], rho=c2[0])

    p(f"\n=== B. transition windows, {gl} ===")
    for kind in ("steady", "trans", "trans_level", "trans_ramp", "trans_stair"):
        try:
            a = np.array([r["B"][g]["canon_wp1"][kind]["r2"] for r in R]); b = np.array([r["B"][g]["w0"][kind]["r2"] for r in R])
            ma = np.array([r["B"][g]["canon_wp1"][kind]["mae_pct"] for r in R]); mb = np.array([r["B"][g]["w0"][kind]["mae_pct"] for r in R])
        except KeyError:
            continue
        n = R[0]["B"][g]["canon_wp1"][kind]["n"]
        p(f"  {kind:12s} n(split1)={n:6d}: R2 recurrent {a.mean():.3f} / W'=0 {b.mean():.3f} / gain {np.mean(a-b):+.3f} (positive in {int((a>b).sum())}/10);  sMAE {ma.mean():.2f}% / {mb.mean():.2f}% (reduction {np.mean(mb-ma):+.2f} pp)")
    gt = np.array([r["B"][g]["canon_wp1"]["trans"]["r2"] - r["B"][g]["w0"]["trans"]["r2"] for r in R])
    gs = np.array([r["B"][g]["canon_wp1"]["steady"]["r2"] - r["B"][g]["w0"]["steady"]["r2"] for r in R])
    c1 = A.contrast(gt, np.zeros(10)); c2 = A.contrast(gt, gs)
    adj = A.holm([c1[3], c2[3]])
    p(f"  B1 gain on transition windows > 0: {c1[0]:+.4f} CI[{c1[1]:+.4f},{c1[2]:+.4f}] p={c1[3]:.3g} holm={adj[0]:.3g} -> {'SUPPORTED' if adj[0]<0.05 and c1[1]>0 else 'not supported'}")
    p(f"  B2 gain(trans) differs from gain(steady): {c2[0]:+.4f} CI[{c2[1]:+.4f},{c2[2]:+.4f}] p={c2[3]:.3g} holm={adj[1]:.3g} -> {'SUPPORTED' if adj[1]<0.05 and (c2[1]>0 or c2[2]<0) else 'not supported'}")
    V[f"B_{g}"] = dict(gain_trans=float(gt.mean()), gain_steady=float(gs.mean()), b1=bool(adj[0] < 0.05 and c1[1] > 0), b2=bool(adj[1] < 0.05 and (c2[1] > 0 or c2[2] < 0)))
open("fu_ab_report.txt", "w").write("\n".join(L_)); json.dump(V, open("fu_ab_verdicts.json", "w"), indent=1)
