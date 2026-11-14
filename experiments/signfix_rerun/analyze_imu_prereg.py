"""Exact pre-registered tests of notes/PREREGISTRATION_imu_recurrence.md on IMU seeds 11-20 (and the same table on seeds 1-10 for reference). Writes notes/RESULTS_imu_recurrence.txt"""
import os, json, sys, numpy as np
from scipy import stats
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"); sys.argv = ["x"]
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
D = "experiments/signfix_rerun/imu"; MODELS = ["canon_wp1", "w0", "canon", "pca_frame", "pca_win", "mlp_ae", "gru_ae"]; rb = np.random.default_rng(0); out = []; P = lambda *a: out.append(" ".join(str(x) for x in a))


def metrics(m, s):
    L = np.load(f"{D}/labels_s{s}.npz"); etr = np.load(f"{D}/{m}_s{s}/etr.npy"); ete = np.load(f"{D}/{m}_s{s}/ete.npy"); mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd
    ytr, yte = (L["tr_speed"] * 4).round().astype(int), (L["te_speed"] * 4).round().astype(int)
    acc = LogisticRegression(max_iter=3000, C=1.0).fit(Z(etr), ytr).score(Z(ete), yte); rng = np.random.default_rng(s); a3 = []
    for rep in range(5):
        idx = []
        for c in np.unique(ytr): subj = rng.choice(np.unique(L["tr_subj"][ytr == c]), 3, replace=False); idx += list(np.where(np.isin(L["tr_subj"], subj) & (ytr == c))[0])
        a3.append(LogisticRegression(max_iter=3000).fit(Z(etr[idx]), ytr[idx]).score(Z(ete), yte))
    rf = RandomForestClassifier(40, random_state=0, n_jobs=2).fit(Z(etr[::4]), ytr[::4]).score(Z(ete), yte)
    return {"lin": acc, "sub3": float(np.mean(a3)), "rf": rf}


def get(m, s):
    f = f"{D}/{m}_s{s}/prereg_metrics.json"
    if not os.path.exists(f): json.dump(metrics(m, s), open(f, "w"))
    return json.load(open(f))


def holm(ps):
    o = np.argsort(ps); adj = np.zeros(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def run(seeds, label):
    R = {m: {str(s): get(m, s) for s in seeds} for m in MODELS}
    P("=" * 100); P(f"{label}: seeds {seeds}")
    for k, nm in (("lin", "speed acc, linear (all labels)"), ("sub3", "speed acc, linear (3 subj/class)"), ("rf", "speed acc, RandomForest")):
        P(f"  {nm}: " + " | ".join(f"{m} {np.mean([R[m][str(s)][k] for s in seeds]):.3f}" for m in MODELS))
    def contrast(a, b, k):
        d = np.array([R[a][str(s)][k] - R[b][str(s)][k] for s in seeds]); bs = [rb.choice(d, len(d)).mean() for _ in range(5000)]
        return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), stats.ttest_1samp(d, 0).pvalue
    P("  H-D1 canon_wp1 - w0, Holm over 3 probes")
    res = [contrast("canon_wp1", "w0", k) for k in ("lin", "sub3", "rf")]; ad = holm([r[3] for r in res]); ok = True
    for k, r, a in zip(("lin", "sub3", "rf"), res, ad): P(f"     {k:5s} d={r[0]:+.3f} CI[{r[1]:+.3f},{r[2]:+.3f}] p_t={r[3]:.3g} holm={a:.3g}"); ok &= (a < 0.05 and r[1] > 0)
    P(f"  H-D1 accepted (all 3 probes Holm<.05 and CI>0): {ok}")
    P("  H-D2 canon_wp1 - baseline, Holm over 4 within each probe")
    for k in ("lin", "sub3", "rf"):
        res = [contrast("canon_wp1", b, k) for b in ("pca_frame", "pca_win", "mlp_ae", "gru_ae")]; ad = holm([r[3] for r in res]); ok2 = True
        for b, r, a in zip(("pca_frame", "pca_win", "mlp_ae", "gru_ae"), res, ad): P(f"     [{k}] vs {b:9s} d={r[0]:+.3f} CI[{r[1]:+.3f},{r[2]:+.3f}] holm={a:.3g}"); ok2 &= (a < 0.05 and r[1] > 0)
        P(f"     [{k}] H-D2 all four pass: {ok2}")
    P("  H-D3 canon - w0 (reported): " + "; ".join(f"{k} d={contrast('canon', 'w0', k)[0]:+.3f} p={contrast('canon', 'w0', k)[3]:.3g}" for k in ("lin", "sub3", "rf")))


if os.environ.get("ONLY"):  # compute-only mode: ONLY=a,b -> seeds list, stops after caching
    for s in [int(x) for x in os.environ["ONLY"].split(",")]:
        for m in MODELS: get(m, s)
    print("cached", os.environ["ONLY"]); raise SystemExit
run(list(range(11, 21)), "REPLICATION seeds 11-20 (pre-registered)"); run(list(range(1, 11)), "EXPLORATORY seeds 1-10 (origin of the hypothesis)")
open("notes/RESULTS_imu_recurrence.txt", "w").write("\n".join(out)); print("\n".join(out))
