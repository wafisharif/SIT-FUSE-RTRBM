"""Round-2 analysis: E1 (synthetic positive control) and E3 (non-RBM baselines on the real data). Run from the repo root.
Pre-registration: notes/PREREGISTRATION_round2.md. Statistics: paired t, Wilcoxon, bootstrap 95% CI (5000, seed 0), Holm within each family."""
import json, glob, os, numpy as np
from scipy import stats
SD = "experiments/signfix_rerun/synth/"; BD = "experiments/signfix_rerun/baselines/"; RD = "experiments/signfix_rerun/seeds/"
OUT = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.append(s)

def ms(x): x = np.asarray(x, float); return f"{x.mean():.3f}±{(x.std(ddof=1) if len(x) > 1 else 0):.3f}"
def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); prev = 0
    for rank, i in enumerate(o): prev = max(prev, min(1, (m - rank) * ps[i])); adj[i] = prev
    return adj
def paired(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); d = x - y
    t, p = stats.ttest_rel(x, y)
    try: w = stats.wilcoxon(x, y).pvalue
    except Exception: w = np.nan
    rng = np.random.RandomState(0); bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, w, dz

def load_synth(model, noise):
    R = {}
    for f in glob.glob(f"{SD}{model}_n{noise}_s*/result.json"):
        r = json.load(open(f))
        if "_lr" in f or r.get("seed", 0) >= 42 or r.get("diverged"): continue
        R[r["seed"]] = r
    return R

def load_bl(ds, model, noise=None):
    R = {}
    pat = f"{BD}{ds}/{model}_s*/result.json" if ds == "real" else f"{BD}{ds}/{model}_n{noise}_s*/result.json"
    for f in glob.glob(pat):
        if "_lr" in f: continue
        r = json.load(open(f)); R[r["seed"]] = r
    return R

# ------------------------------------------------------------------ E1
P("=" * 100); P("E1  SYNTHETIC ORDER-SENSITIVE POSITIVE CONTROL (direction probe: chance 0.5)")
for noise in ("0.2", "0.5"):
    P("-" * 100); P(f"noise = {noise}")
    R = {m: load_synth(m, noise) for m in ("w0", "canon", "canon_wp1", "crbm")}
    P("n per RBM model:", {m: len(R[m]) for m in R})
    P(f"{'model':12}{'dir_acc':>14}{'dir_train_acc':>16}{'test_mse':>14}{'cos_last_R2':>14}{'sin_last_R2':>14}{'pred_skill':>14}")
    for m in R:
        rr = list(R[m].values())
        P(f"{m:12}{ms([r['probe_direction_acc'] for r in rr]):>14}{ms([r['probe_direction_train_acc'] for r in rr]):>16}{ms([r['test_mse'] for r in rr]):>14}"
          f"{ms([r['probe_cos_last_r2'] for r in rr]):>14}{ms([r['probe_sin_last_r2'] for r in rr]):>14}{ms([r['pred_skill'] for r in rr]):>14}")
    rr = list(R["w0"].values())
    for k in ("ref_mean_skill", "ref_persistence_skill", "ref_ar1_ridge_skill", "ref_ar5_ridge_skill"):
        P(f"  reference predictor {k:24} {ms([r[k] for r in rr])}")
    P("paired contrasts (A - B), seeds common to A and B; Holm within this block")
    rows = []
    for a, b in (("canon", "w0"), ("canon_wp1", "w0"), ("crbm", "w0"), ("canon_wp1", "canon")):
        ss = sorted(set(R[a]) & set(R[b]))
        for k in ("probe_direction_acc", "pred_skill", "test_mse"):
            x = [R[a][s][k] for s in ss]; y = [R[b][s][k] for s in ss]; rows.append((a, b, k, len(ss)) + paired(x, y))
    adj = holm([r[7] for r in rows])
    for r, pa in zip(rows, adj):
        P(f"  {r[0]:10}-{r[1]:6} {r[2]:20} n={r[3]:2d} d={r[4]:+9.4f} CI[{r[5]:+8.4f},{r[6]:+8.4f}] p={r[7]:.4g} wilcox={r[8]:.4g} dz={r[9]:+.2f} holm={pa:.4g}")
    P("  H1 (pre-registered): canon - w0 direction accuracy >= +0.05 ->", "SUPPORTED" if (np.mean([R['canon'][s]['probe_direction_acc'] - R['w0'][s]['probe_direction_acc'] for s in sorted(set(R['canon']) & set(R['w0']))]) >= 0.05) else "NOT SUPPORTED")

P("-" * 100); P("E1b  EXPLORATORY (Addendum A): learning-rate sensitivity, noise 0.2, seeds 1-5. lr 0.01 = pre-registered val-MSE-selected; 0.1/0.3 are NOT val-selected (val MSE is worse there)")
def load_lr(model, lr):
    R = {}
    for s in range(1, 6):
        f = f"{SD}{model}_n0.2_s{s}" + ("" if lr == "0.01" else f"_lr{lr}") + "/result.json"
        if os.path.exists(f): R[s] = json.load(open(f))
    return R
rows = []
for lr in ("0.01", "0.1", "0.3"):
    W = load_lr("w0", lr); C = load_lr("canon_wp1", lr)
    for nm, R in (("w0", W), ("canon_wp1", C)):
        rr = list(R.values())
        P(f"  lr={lr:5} {nm:10} n={len(rr)} dir_acc={ms([r['probe_direction_acc'] for r in rr])} test_mse={ms([r['test_mse'] for r in rr])} val_mse={ms([r['val_mse_final'] for r in rr])} pred_skill={ms([r['pred_skill'] for r in rr])}")
    ss = sorted(set(W) & set(C))
    for k in ("probe_direction_acc", "pred_skill", "test_mse"):
        rows.append((lr, k, len(ss)) + paired([C[s][k] for s in ss], [W[s][k] for s in ss]))
adj = holm([r[6] for r in rows])
for r, pa in zip(rows, adj):
    P(f"  lr={r[0]:5} canon_wp1 - w0 {r[1]:20} n={r[2]} d={r[3]:+8.4f} CI[{r[4]:+8.4f},{r[5]:+8.4f}] p={r[6]:.4g} wilcox={r[7]:.4g} dz={r[8]:+.2f} holm={pa:.4g}")

P("-" * 100); P("Validity gates and non-RBM controls (synthetic; direction probe accuracy / one-step prediction skill)")
for noise in ("0.2", "0.5"):
    P(f"noise = {noise}")
    for m in ("rawmean", "pca_frame", "mlp_ae", "pca_win", "gru_ae", "lstm_ae", "lstm_s2s", "gru_clf", "gru_pred"):
        R = load_bl("synth", m, noise)
        if not R: continue
        rr = list(R.values())
        extra = f" pred_skill={ms([r['pred_skill'] for r in rr])}" if m == "gru_pred" else ""
        P(f"  {m:10} n={len(rr):2d} dir_acc={ms([r['probe_direction_acc'] for r in rr])}{extra}" + (f" test_mse={ms([r['test_mse'] for r in rr])}" if m not in ("rawmean", "gru_clf") else ""))
    g = load_bl("synth", "gru_pred", noise)
    if g:
        rr = list(g.values())
        for k in ("ref_mean_skill", "ref_persistence_skill", "ref_ar1_ridge_skill", "ref_ar5_ridge_skill"): P(f"  reference {k:24} {ms([r[k] for r in rr])}")
    free = [np.mean([r['probe_direction_acc'] for r in load_bl('synth', m, noise).values()]) for m in ("rawmean", "pca_frame", "mlp_ae") if load_bl('synth', m, noise)]
    gc = load_bl('synth', 'gru_clf', noise)
    if free and gc:
        P(f"  GATE (i) order-free controls <= 0.6: {['%.3f' % f for f in free]} -> {'PASS' if max(free) <= 0.6 else 'FAIL'};  GATE (ii) supervised GRU >= 0.95: {np.mean([r['probe_direction_acc'] for r in gc.values()]):.3f} -> {'PASS' if np.mean([r['probe_direction_acc'] for r in gc.values()]) >= 0.95 else 'FAIL'}")

# ------------------------------------------------------------------ E3
P("=" * 100); P("E3  NON-RBM BASELINES vs RBMs ON THE REAL REACH DATA (identical splits/probes; 10 seeds)")
def load_rbm(m):
    R = {}
    for f in glob.glob(f"{RD}{m}_s*/result.json"):
        r = json.load(open(f))
        if "_" in os.path.basename(os.path.dirname(f)).split("_s")[-1] or r.get("mask") or r.get("diverged") or r["seed"] >= 100: continue
        R[r["seed"]] = r
    return R
MODELS = {"canon": load_rbm("canon"), "w0": load_rbm("w0"), "gated": load_rbm("gated"), "crbm": load_rbm("crbm")}
for m in ("pca_win", "pca_frame", "mlp_ae", "gru_ae", "lstm_ae", "lstm_s2s", "gru_pred"): MODELS[m] = load_bl("real", m)
def val(r, k):
    if k.startswith("probe_"): return r["probe_r2"][k[6:]]
    return r[k]
KEYS = ["test_mse", "r2_median", "tv_sil", "te_sil", "pc1", "probe_phase", "probe_reach_mean", "probe_reach_trend", "probe_speed", "probe_vel_change", "nmi_phase"]
P("n per model:", {m: len(MODELS[m]) for m in MODELS})
P(f"{'metric':20}" + "".join(f"{m:>15}" for m in MODELS))
for k in KEYS:
    P(f"{k:20}" + "".join(f"{ms([val(r, k) for r in MODELS[m].values()]):>15}" for m in MODELS))
P("(gru_pred is a one-step predictor, not an autoencoder: its test_mse/r2 are prediction errors on the same windows)")
P("\npaired contrasts, baseline - canon (seeds common), Holm within the family of all listed tests")
rows = []
for b in ("pca_frame", "pca_win", "mlp_ae", "gru_ae", "lstm_ae", "lstm_s2s", "gru_pred"):
    ss = sorted(set(MODELS[b]) & set(MODELS["canon"]))
    for k in ("test_mse", "r2_median", "tv_sil", "probe_phase", "probe_speed", "probe_vel_change", "probe_reach_trend"):
        rows.append((b, k, len(ss)) + paired([val(MODELS[b][s], k) for s in ss], [val(MODELS["canon"][s], k) for s in ss]))
adj = holm([r[6] for r in rows])
for r, pa in zip(rows, adj):
    P(f"  {r[0]:10}-canon {r[1]:18} n={r[2]:2d} d={r[3]:+9.4f} CI[{r[4]:+8.4f},{r[5]:+8.4f}] p={r[6]:.4g} wilcox={r[7]:.4g} dz={r[8]:+.2f} holm={pa:.4g}")
P("\nSpearman correlation between reconstruction R2 and silhouette across all (model, seed) runs listed above:")
xs = [(val(r, "r2_median"), val(r, "tv_sil")) for m in MODELS if m != "gru_pred" for r in MODELS[m].values()]
rho, p = stats.spearmanr([a for a, b in xs], [b for a, b in xs]); P(f"  n={len(xs)} rho={rho:+.3f} p={p:.3g}")

# ------------------------------------------------------------------ E2 + E4(ARI)
P("=" * 100); P("E2  ONE-STEP-AHEAD PREDICTION ON THE REAL REACH DATA (seeds 1-5; fresh reruns suffix _p; t>=5; standardised units; skill = 1 - MSE/MSE(train-mean))")
def load_p(m):
    R = {}
    for s in range(1, 6):
        f = f"{RD}{m}_s{s}_p/result.json"
        if os.path.exists(f): R[s] = json.load(open(f))
    return R
PR = {m: load_p(m) for m in ("w0", "canon", "canon_wp1", "crbm")}
P("n per model:", {m: len(PR[m]) for m in PR})
P(f"{'model':12}{'pred_skill':>16}{'pred_mse':>14}{'test_mse':>16}{'tv_sil':>14}")
for m in PR:
    rr = list(PR[m].values()); P(f"{m:12}{ms([r['pred_skill'] for r in rr]):>16}{ms([r['pred_mse'] for r in rr]):>14}{ms([r['test_mse'] for r in rr]):>16}{ms([r['tv_sil'] for r in rr]):>14}")
rr = list(PR["w0"].values())
for k in ("ref_mean_skill", "ref_persistence_skill", "ref_ar1_ridge_skill", "ref_ar5_ridge_skill"): P(f"  reference predictor {k:24} {ms([r[k] for r in rr])}")
GP = {s: r for s, r in load_bl("real", "gru_pred").items() if s <= 5}
P(f"  GRU one-step predictor (trained, seeds 1-5)   pred_skill = {ms([r['pred_skill'] for r in GP.values()])}")
rows = []
for a, b in (("canon", "w0"), ("canon_wp1", "w0"), ("crbm", "w0"), ("canon_wp1", "canon")):
    ss = sorted(set(PR[a]) & set(PR[b]))
    for k in ("pred_skill", "test_mse"):
        rows.append((a, b, k, len(ss)) + paired([PR[a][s][k] for s in ss], [PR[b][s][k] for s in ss]))
adj = holm([r[7] for r in rows])
for r, pa in zip(rows, adj):
    P(f"  {r[0]:10}-{r[1]:6} {r[2]:12} n={r[3]} d={r[4]:+9.4f} CI[{r[5]:+8.4f},{r[6]:+8.4f}] p={r[7]:.4g} wilcox={r[8]:.4g} dz={r[9]:+.2f} holm={pa:.4g}")

P("-" * 100); P("E4  SAME-CONFIGURATION RERUN CONTROL FOR ARI (k-means k=10 on stored embeddings, random_state=seed; seeds 1-5)")
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
def lab(m, s, suf):
    e = np.load(f"{RD}{m}_s{s}{suf}/etv.npy").astype(np.float32); return KMeans(10, n_init=20, random_state=s).fit(e).labels_
pairs = {"canon vs canon-rerun": ("canon", "", "canon", "_p"), "w0 vs w0-rerun": ("w0", "", "w0", "_p"), "canon vs w0": ("canon", "", "w0", ""),
         "canon-rerun vs w0-rerun": ("canon", "_p", "w0", "_p"), "canon vs w0-rerun": ("canon", "", "w0", "_p"), "w0 vs canon-rerun": ("w0", "", "canon", "_p")}
for nm, (m1, s1, m2, s2) in pairs.items():
    v = [ARI(lab(m1, s, s1), lab(m2, s, s2)) for s in range(1, 6)]
    P(f"  ARI {nm:26} {ms(v)}   per-seed {[round(x, 3) for x in v]}")
open("notes/RESULTS_round2_E1_E3.txt", "w").write("\n".join(OUT) + "\n")
