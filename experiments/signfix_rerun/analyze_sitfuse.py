"""Analysis for notes/PREREGISTRATION_sitfuse_pipeline.md. Writes notes/RESULTS_sitfuse_pipeline.txt."""
import json, glob, os, sys
import numpy as np
from scipy import stats
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO)
ENCS = ["canon", "w0", "canon_wp1", "gated", "pca_frame", "pca_win", "mlp_ae", "gru_ae", "rawmean"]
NAMES = {"canon": "RTDBN canonical", "w0": "RTDBN W'=0", "canon_wp1": "RTDBN W' lr x1", "gated": "RTDBN gated", "pca_frame": "PCA frame-wise",
         "pca_win": "PCA window", "mlp_ae": "MLP-AE frame-wise", "gru_ae": "GRU-AE causal", "rawmean": "raw time-mean (no encoder)"}
R = {e: {} for e in ENCS}
for e in ENCS:
    for f in glob.glob(f"experiments/signfix_rerun/sitfuse/{e}_s*/result.json"):
        r = json.load(open(f)); R[e][r["seed"]] = r
out = []
P = lambda s="": out.append(s)
rng = np.random.default_rng(0)


def boot_ci(d, n=20000):
    d = np.asarray(d); b = rng.choice(d, (n, len(d))).mean(1); return np.percentile(b, [2.5, 97.5])


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(o): run = max(run, (m - rank) * ps[i]); adj[i] = min(1, run)
    return adj


def paired(a, b):
    d = np.asarray(a) - np.asarray(b); t = stats.ttest_rel(a, b);
    try: w = stats.wilcoxon(a, b).pvalue
    except ValueError: w = 1.0
    lo, hi = boot_ci(d); return d.mean(), lo, hi, t.pvalue, w, d.mean() / (d.std(ddof=1) + 1e-12)


P("SIT-FUSE PIPELINE STUDY: frozen encoder -> SIT-FUSE IIC head (RTDBN_DC recipe) -> held-out test windows. Seeds = encoder seeds; each cell is the mean of 2 head seeds.")
for var, vname in (("z", "PRIMARY: embeddings z-scored with train statistics"), ("raw", "SECONDARY: raw embeddings as SIT-FUSE feeds them")):
    P("=" * 110); P(f"{vname}"); P("=" * 110)
    keys = [("nmi_phase", "NMI vs phase deciles (PRIMARY)"), ("nmi_speed", "NMI vs speed terciles"), ("nmi_reach_trend", "NMI vs reach-trend terciles"),
            ("usage_te", "IIC clusters used (of 10), test"), ("stability_ari", "head-seed stability ARI"), ("km_nmi_phase", "k-means (k=10) NMI vs phase, same inputs")]
    P(f"{'encoder':30}{'n':>3}" + "".join(f"{k[0][:18]:>20}" for k in keys))
    for e in ENCS:
        row = f"{NAMES[e]:30}{len(R[e]):>3}"
        for k, _ in keys:
            v = [r[f"{var}_{k}"] for r in R[e].values()]; row += f"{np.mean(v):>12.3f}±{np.std(v, ddof=1) if len(v) > 1 else 0:<6.3f}" if v else f"{'-':>20}"
        P(row)
    P("")
    for k, desc in keys[:3] + keys[4:5]:
        rows = []
        for e in ENCS[1:]:
            ss = sorted(set(R["canon"]) & set(R[e]))
            if len(ss) < 3: continue
            a = [R["canon"][s][f"{var}_{k}"] for s in ss]; b = [R[e][s][f"{var}_{k}"] for s in ss]; rows.append((e, len(ss)) + paired(a, b))
        adj = holm([r[5] for r in rows])
        P(f"Paired contrasts, canonical minus X, outcome = {desc}  (Holm within this family of {len(rows)})")
        for r, pa in zip(rows, adj):
            P(f"  canon - {r[0]:10} n={r[1]:2d} d={r[2]:+.4f} CI[{r[3]:+.4f},{r[4]:+.4f}] p_t={r[5]:.4g} p_w={r[6]:.4g} dz={r[7]:+.2f} holm={pa:.4g}")
        P("")
P("Decision rule (preregistered): 'useful in SIT-FUSE' needs canonical to beat BOTH W'=0 and the best non-RTDBN encoder on primary (z, phase NMI) with Holm p<0.05 and bootstrap CI excluding 0.")
z = {e: np.mean([r["z_nmi_phase"] for r in R[e].values()]) for e in ENCS if R[e]}
best_base = max([e for e in ("pca_frame", "pca_win", "mlp_ae", "gru_ae", "rawmean") if e in z], key=lambda e: z[e])
P(f"Best non-RTDBN input by mean primary NMI: {NAMES[best_base]} ({z[best_base]:.3f}); canonical {z['canon']:.3f}; W'=0 {z['w0']:.3f}.")
open("notes/RESULTS_sitfuse_pipeline.txt", "w").write("\n".join(out)); print("\n".join(out))
