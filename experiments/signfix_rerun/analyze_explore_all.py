"""Aggregate anomaly / imputation / generation exploration over seeds 1-15 (discovery 1-5, confirm 6-15). Writes notes/RESULTS_exploration_all.txt
Paired by seed. For each row, canon is compared with EVERY other method (no post-hoc selection); CI = bootstrap 95% on the paired mean difference; p = paired t, Holm within row."""
import json, glob, numpy as np
from scipy import stats
rng = np.random.default_rng(0); out = []; P = lambda *a: out.append(" ".join(str(x) for x in a))
S_ALL = list(range(1, 16)); S_C = list(range(6, 16))
ld = lambda kind, s: json.load(open(f"experiments/signfix_rerun/explore/{kind}_s{s}.json"))


def cmp(a, b):  # paired arrays a (canon) - b
    d = np.asarray(a) - np.asarray(b); bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), stats.ttest_1samp(d, 0).pvalue if d.std() > 0 else 1.0


def holm(ps):
    o = np.argsort(ps); adj = np.zeros(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def table(title, rows, ref, higher_better, seeds):
    P(f"\n{title}  (n={len(seeds)} seeds; mean over seeds; diff = {ref} - X, {'positive' if higher_better else 'negative'} favours {ref})")
    for rname, series in rows.items():
        ks = [k for k in series if k != ref]; r = np.array([series[ref][i] for i in range(len(seeds))]); P(f"  [{rname}] {ref}={r.mean():.3f}")
        res = [cmp(r, series[k]) for k in ks]; ad = holm([x[3] for x in res])
        for k, x, a in zip(ks, res, ad): P(f"     {k:16s} mean={np.mean(series[k]):8.3f}  diff={x[0]:+.3f} CI[{x[1]:+.3f},{x[2]:+.3f}] holm_p={a:.3g}")


for tag, seeds in (("DISCOVERY seeds 1-5", list(range(1, 6))), ("CONFIRM seeds 6-15", S_C)):
    P("=" * 110); P(tag)
    A = [ld("anomaly", s)["auroc"] for s in seeds]; keys = list(A[0]["reverse"])
    sel = ["canon:fe", "canon:pe", "pca_win:err", "gru_pred:err", "ar5:err", "mahal_diff", "mahal_frame", "gru_ae:err", "mlp_ae:err", "w0:fe", "canon_wp1:fe"]
    rows = {t: {k: [a[t][k] for a in A] for k in sel} for t in A[0]}
    table("ANOMALY AUROC (0.5=chance)", rows, "canon:fe", True, seeds)
    I = [ld("impute", s)["rmse"] for s in seeds]; ms = list(I[0])
    rows = {m: {k: [a[m][k] for a in I] for k in I[0][m]} for m in ms}
    table("IMPUTATION RMSE (lower better)", rows, "rbm_canon", False, seeds)
    G = [ld("generate2", s)["res"] for s in seeds]
    rows = {"disc_auc (lower=more realistic, 0.5 ideal)": {k: [g[k]["disc_auc"] for g in G] for k in G[0]}, "mmd2": {k: [g[k]["mmd2"] for g in G] for k in G[0]}}
    table("GENERATION", rows, "rbm_canon", False, seeds)
open("notes/RESULTS_exploration_all.txt", "w").write("\n".join(out)); print("\n".join(out))
