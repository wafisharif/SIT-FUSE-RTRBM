"""R6 gait: dependence of the recurrence contrast on the W' learning-rate multiplier (PREREGISTRATION_17 R6, Addendum B).
Per-cohort lr of the paper (0.1 cohort 1, 0.3 cohort 2). Multipliers: 0.01 (stored 'canon'), 0.1 (new 'canon_wp01', cohort 2 only: the cohort-1 runs were stopped by decision before completion and are NOT reported,
as Addendum B requires all ten splits), 1.0 (stored 'canon_wp1', the paper's gait model). Contrast = model minus W'=0 at the same lr, subject-level inference, Holm over multiplier x probe within the cohort.
Pre-registered reading rule: dependence is supported for a probe if one multiplier's contrast is positive and Holm-significant and another's is not, and the CI of their difference excludes zero.
Writes out/gait_mult.txt/json."""
import os, sys, json
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from rv_stats import Appearances, subject_diffs, subject_inference, holm
CACHE = "experiments/tmlr_review/cache"; OUT = "experiments/tmlr_review/out"
SEEDS_BY = {"c1": list(range(11, 21)), "c2": list(range(1, 11))}; PROBES = ("lin", "rf")
MODELS = {"c1": [("canon", 0.01), ("canon_wp1", 1.0)], "c2": [("canon", 0.01), ("canon_wp01", 0.1), ("canon_wp1", 1.0)]}
lines = []; res = {}
def P(*a):
    lines.append(" ".join(str(x) for x in a)); print(lines[-1])
for c in ("c1", "c2"):
    S = SEEDS_BY[c]; P("=" * 100); P({"c1": "Cohort 1 (splits 11-20, lr 0.1)", "c2": "Cohort 2 (splits 1-10, lr 0.3)"}[c])
    ref = {s: np.load(f"{CACHE}/{c}/w0_s{s}.npz")["te_subj"] for s in S}
    def app(m, pr):
        n, cor = {}, {}
        for s in S:
            z = np.load(f"{CACHE}/{c}/{m}_s{s}.npz"); assert np.array_equal(z["te_subj"], ref[s]); u = np.unique(z["te_subj"])
            n[s] = {int(j): int((z["te_subj"] == j).sum()) for j in u}; cor[s] = {int(j): int(z["correct_" + pr][z["te_subj"] == j].sum()) for j in u}
        return Appearances(n, cor)
    A = {(m, pr): app(m, pr) for m in ["w0"] + [m for m, _ in MODELS[c]] for pr in PROBES}
    P("  split-level mean accuracy: " + "; ".join(f"{m}({mu}) " + "/".join(f"{np.mean([np.load(f'{CACHE}/{c}/{m}_s{s}.npz')['correct_'+pr].mean() for s in S]):.3f}" for pr in PROBES) for m, mu in MODELS[c]) + "; W'=0 " + "/".join(f"{np.mean([np.load(f'{CACHE}/{c}/w0_s{s}.npz')['correct_'+pr].mean() for s in S]):.3f}" for pr in PROBES) + "   (lin/rf)")
    items = []
    for m, mu in MODELS[c]:
        for pr in PROBES:
            cl, d = subject_diffs(A[(m, pr)], A[("w0", pr)]); items.append((m, mu, pr, subject_inference(d), d))
    adj = holm([it[3]["p"] for it in items]); res[c] = {"vs_w0": {}, "diff": {}}
    P(f"  model minus W'=0, subject-level (Holm over {len(items)})")
    for (m, mu, pr, inf, d), a in zip(items, adj):
        P(f"     x{mu:<5} [{pr:3s}] {inf['mean']:+.3f} CI[{inf['lo']:+.3f},{inf['hi']:+.3f}] perm p={inf['p']:.4g} Holm={a:.4g} | positive in {inf['share_pos']*100:.0f}% of {inf['n']} subjects")
        res[c]["vs_w0"][f"{mu}|{pr}"] = dict(inf, holm=float(a))
    P("  differences between multipliers (model A minus model B), subject-level")
    pairs = [("canon_wp1", "canon")] + ([("canon_wp01", "canon"), ("canon_wp1", "canon_wp01")] if c == "c2" else [])
    mu_of = dict(MODELS[c])
    for a_, b_ in pairs:
        for pr in PROBES:
            cl, d = subject_diffs(A[(a_, pr)], A[(b_, pr)]); inf = subject_inference(d)
            P(f"     x{mu_of[a_]} - x{mu_of[b_]} [{pr:3s}] {inf['mean']:+.3f} CI[{inf['lo']:+.3f},{inf['hi']:+.3f}] perm p={inf['p']:.4g}")
            res[c]["diff"][f"{mu_of[a_]}-{mu_of[b_]}|{pr}"] = inf
json.dump(res, open(f"{OUT}/gait_mult.json", "w"), indent=1, default=float); open(f"{OUT}/gait_mult.txt", "w").write("\n".join(lines))
