"""Study G analysis exactly as notes/PREREGISTRATION_lowlr_control.md. Cached per (dir) prereg_metrics.json; ONLY=seed list computes caches only.
Writes notes/RESULTS_lowlr_control.txt"""
import os, json, sys, numpy as np
from scipy import stats
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"); sys.argv = ["x"]
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
D = "experiments/signfix_rerun/imu_bai"; rb = np.random.default_rng(0); out = []; P = lambda *a: out.append(" ".join(str(x) for x in a))
def metrics(name, s):
    L = np.load(f"{D}/labels_s{s}.npz"); etr = np.load(f"{D}/{name}/etr.npy"); ete = np.load(f"{D}/{name}/ete.npy"); mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd
    ytr, yte = (L["tr_speed"] * 4).round().astype(int), (L["te_speed"] * 4).round().astype(int)
    acc = LogisticRegression(max_iter=3000, C=1.0).fit(Z(etr), ytr).score(Z(ete), yte); rng = np.random.default_rng(s); a3 = []
    for rep in range(5):
        idx = []
        for c in np.unique(ytr): subj = rng.choice(np.unique(L["tr_subj"][ytr == c]), 3, replace=False); idx += list(np.where(np.isin(L["tr_subj"], subj) & (ytr == c))[0])
        a3.append(LogisticRegression(max_iter=3000).fit(Z(etr[idx]), ytr[idx]).score(Z(ete), yte))
    rf = RandomForestClassifier(40, random_state=0, n_jobs=2).fit(Z(etr[::4]), ytr[::4]).score(Z(ete), yte)
    return {"lin": acc, "sub3": float(np.mean(a3)), "rf": rf}
def get(name, s):
    f = f"{D}/{name}/prereg_metrics.json"
    if not os.path.exists(f): json.dump(metrics(name, s), open(f, "w"))
    return json.load(open(f))
LRS = [("0.03", "_lr0.03"), ("0.1", "_lr0.1"), ("0.3", "")]; RBM = ["canon_wp1", "w0"]; BASE = ["pca_frame", "pca_win", "mlp_ae", "gru_ae"]
def names(seed):
    n = [(m, lr, f"{m}_s{seed}{suf}") for lr, suf in LRS for m in RBM] + [(b, "-", f"{b}_s{seed}") for b in BASE]
    return n
if os.environ.get("ONLY"):
    for s in [int(x) for x in os.environ["ONLY"].split(",")]:
        for m, lr, nm in names(s):
            if os.path.exists(f"{D}/{nm}/ete.npy"): get(nm, s)
    print("cached", os.environ["ONLY"]); raise SystemExit
seeds = list(range(1, 11)); R = {}
for s in seeds:
    for m, lr, nm in names(s): R[(m, lr, s)] = get(nm, s)
def holm(ps):
    o = np.argsort(ps); adj = np.zeros(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
def contrast(a, b, k):
    d = np.array([R[(*a, s)][k] - R[(*b, s)][k] for s in seeds]); bs = [rb.choice(d, len(d)).mean() for _ in range(5000)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), stats.ttest_1samp(d, 0).pvalue
P("STUDY G: low-lr control, Bailey 2021 cohort, splits 1-10 (pre-registered)")
P("Mean accuracy (lin | sub3 | rf):")
for m in RBM:
    for lr, _ in LRS: P(f"  {m:10s} lr={lr:5s} " + " | ".join(f"{np.mean([R[(m, lr, s)][k] for s in seeds]):.3f}" for k in ("lin", "sub3", "rf")))
for b in BASE: P(f"  {b:10s} lr=-     " + " | ".join(f"{np.mean([R[(b, '-', s)][k] for s in seeds]):.3f}" for k in ("lin", "sub3", "rf")))
P("G1 recurrence robustness: canon_wp1 - w0, Holm over 6 (2 new lr x 3 probes); lr 0.3 shown for reference (Study E, own Holm over 3)")
res = []; keys = []
for lr in ("0.03", "0.1"):
    for k in ("lin", "sub3", "rf"): res.append(contrast(("canon_wp1", lr), ("w0", lr), k)); keys.append((lr, k))
ad = holm([r[3] for r in res]); claim = {}
for (lr, k), r, a in zip(keys, res, ad):
    P(f"   lr={lr:5s} {k:5s} d={r[0]:+.4f} CI[{r[1]:+.4f},{r[2]:+.4f}] p_t={r[3]:.3g} holm6={a:.3g}"); claim.setdefault(lr, []).append(a < 0.05 and r[1] > 0)
for k in ("lin", "sub3", "rf"): r = contrast(("canon_wp1", "0.3"), ("w0", "0.3"), k); P(f"   lr=0.3   {k:5s} d={r[0]:+.4f} CI[{r[1]:+.4f},{r[2]:+.4f}] p_t={r[3]:.3g}  (reference)")
for lr in ("0.03", "0.1"): P(f"   recurrence claimed at lr={lr}: {all(claim[lr])}")
P("G2 canon_wp1 - baseline, Holm over 4 within (lr, probe)")
rfpass = {}
for lr, _ in LRS:
    for k in ("lin", "sub3", "rf"):
        rs = [contrast(("canon_wp1", lr), (b, "-"), k) for b in BASE]; a4 = holm([r[3] for r in rs]); ok = all((a < 0.05 and r[1] > 0) for r, a in zip(rs, a4))
        P(f"   lr={lr:5s} [{k}] " + "; ".join(f"vs {b} d={r[0]:+.3f} holm={a:.3g}" for b, r, a in zip(BASE, rs, a4)) + f"  ALL4={ok}")
        if k == "rf": rfpass[lr] = ok
P("Conclusion rule: (i) no recurrence claim at either new lr:", not any(all(claim[lr]) for lr in claim), "; (ii) RF all-4 outcome same at both new lr:", rfpass["0.03"] == rfpass["0.1"], f"(0.03:{rfpass['0.03']}, 0.1:{rfpass['0.1']}, 0.3:{rfpass['0.3']})")
open("notes/RESULTS_lowlr_control.txt", "w").write("\n".join(out)); print("\n".join(out))
