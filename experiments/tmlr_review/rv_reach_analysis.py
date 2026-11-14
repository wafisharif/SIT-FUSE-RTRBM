"""Reach study: episode-level inference (R3), W' multiplier sweep (R6) and frame-shuffle diagnostic (R5) from the cache built by rv_reach_cache.py.
Estimand: mean over the 10 splits of the split-level probe R^2 (as in the paper). Uncertainty: (a) paper-style - paired over splits; (b) cluster bootstrap over the 85 episodes that appear in at least
one test set (episodes resampled with multiplicity, every split's R^2 recomputed from exact sufficient statistics) - this accounts for episodes repeated across splits.
p values: two-sided percentile-bootstrap p (2*min(P(stat<=0),P(stat>=0))), 10,000 resamples, seed 0. Writes out/reach_main.txt and out/reach_main.json."""
import os, sys, json, glob
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from rv_stats import holm, paired_seed_contrast
CACHE = "experiments/tmlr_review/cache/reach"; OUT = "experiments/tmlr_review/out"; os.makedirs(OUT, exist_ok=True)
SEEDS = list(range(1, 11)); TARGETS = ("phase", "reach_trend", "speed"); B = 10000
lines = []
def P(*a):
    lines.append(" ".join(str(x) for x in a)); print(lines[-1])
def Z(name, s): return np.load(f"{CACHE}/{name}_s{s}.npz")

# global episode list
EPS = sorted({int(e) for s in SEEDS for e in np.unique(Z("canon", s)["eid"])}); EPOS = {e: i for i, e in enumerate(EPS)}
P(f"episodes that appear in at least one test set: {len(EPS)} of 100")


class Mat:
    def __init__(self, name, key, target):
        n = len(SEEDS); m = len(EPS); self.N = np.zeros((n, m)); self.Sy = np.zeros((n, m)); self.Syy = np.zeros((n, m)); self.SSE = np.zeros((n, m))
        for si, s in enumerate(SEEDS):
            z = Z(name, s); eid = z["eid"]; y = z["y_" + target]; p = z[f"{key}_{target}"]
            for e in np.unique(eid):
                k = eid == e; j = EPOS[int(e)]; self.N[si, j] = k.sum(); self.Sy[si, j] = y[k].sum(); self.Syy[si, j] = (y[k] ** 2).sum(); self.SSE[si, j] = ((y[k] - p[k]) ** 2).sum()
    def r2(self, w):
        N = self.N @ w; ok = N > 0; sst = self.Syy @ w - (self.Sy @ w) ** 2 / np.where(ok, N, 1); sse = self.SSE @ w
        out = np.full(len(N), np.nan); out[ok] = 1 - sse[ok] / sst[ok]; return out


_M = {}
def mat(name, key, target):
    k = (name, key, target)
    if k not in _M: _M[k] = Mat(name, key, target)
    return _M[k]


rngw = np.random.default_rng(0); W = np.stack([np.bincount(rngw.integers(0, len(EPS), len(EPS)), minlength=len(EPS)).astype(float) for _ in range(B)])  # shared resamples (paired across contrasts)
ONES = np.ones(len(EPS))


def contrast(A, Bm):
    """A, Bm: Mat. Returns paper-style (over splits) and episode-cluster results for mean_s(R2_A - R2_B)."""
    dA, dB = A.r2(ONES), Bm.r2(ONES); d = dA - dB; seedlvl = paired_seed_contrast(dA, dB)
    bs = np.array([np.nanmean(A.r2(w) - Bm.r2(w)) for w in W]); lo, hi = np.percentile(bs, [2.5, 97.5]); p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1.0 / B)
    return dict(mean=float(np.nanmean(d)), seed_ci=[seedlvl[1], seedlvl[2]], seed_p=seedlvl[3], ep_ci=[float(lo), float(hi)], ep_p=float(p), pos_splits=int((d > 0).sum()))


def show(lab, r, extra=""):
    P(f"   {lab:44s} {r['mean']:+.3f} | over splits CI[{r['seed_ci'][0]:+.3f},{r['seed_ci'][1]:+.3f}] p={r['seed_p']:.3g} | episode-cluster CI[{r['ep_ci'][0]:+.3f},{r['ep_ci'][1]:+.3f}] p={r['ep_p']:.3g}  {extra}")


res = {}
# ---- gate: Table 3 reproduction
PAPER3 = {"canon": dict(phase=.786, reach_trend=.365, speed=.790), "w0": dict(phase=.779, reach_trend=.376, speed=.825)}
PAPERB = {"pca_win": dict(phase=.808, reach_trend=.660, speed=.329), "pca_frame": dict(phase=.805, reach_trend=.540, speed=.345), "mlp_ae": dict(phase=.803, reach_trend=.531, speed=.327), "gru_ae": dict(phase=.801, reach_trend=.531, speed=.326)}
P("\n[Gate] probe R^2 means over the 10 splits recomputed from float32 embeddings vs the paper (Tables 3 and baselines)")
bad = 0
for nm, ref in {**PAPER3, **PAPERB}.items():
    mine = {t: float(np.nanmean(mat(nm, "p0", t).r2(ONES))) for t in TARGETS}
    P(f"   {nm:10s} " + "  ".join(f"{t}: {mine[t]:.3f} (paper {ref[t]:.3f})" for t in TARGETS))
    bad += sum(round(mine[t], 3) != ref[t] for t in TARGETS)
P(f"   cells not matching to 3 decimals: {bad} of {3 * len(PAPER3) + 3 * len(PAPERB)} (a window-pooled R^2 per split is used here; the stored value is the same quantity)")
res["gate_bad_cells"] = bad
# ---- Table 3 family: canon vs w0
P("\n[R3] canonical RTRBM (W' x0.01) minus W'=0: episode-level uncertainty (Holm over 3 probes)")
fam = [(t, contrast(mat("canon", "p0", t), mat("w0", "p0", t))) for t in TARGETS]; ad = holm([r["ep_p"] for _, r in fam])
for (t, r), a in zip(fam, ad): show(f"canon - W'=0 [{t}]", r, f"Holm(episode)={a:.3g}")
res["canon_vs_w0"] = {t: r for t, r in fam}
# ---- canonical vs baselines (Holm over 12)
P("\n[R3] canonical RTRBM minus learned baselines (Holm over 4 baselines x 3 probes = 12)")
items = [(b, t, contrast(mat("canon", "p0", t), mat(b, "p0", t))) for b in ("pca_win", "pca_frame", "mlp_ae", "gru_ae") for t in TARGETS]
ad = holm([r["ep_p"] for _, _, r in items]); ad_seed = holm([r["seed_p"] for _, _, r in items])
for (b, t, r), a, a2 in zip(items, ad, ad_seed): show(f"canon - {b} [{t}]", r, f"Holm(episode)={a:.3g} Holm(splits)={a2:.3g}")
res["canon_vs_baselines"] = {f"{b}|{t}": dict(r, holm_episode=float(a), holm_splits=float(a2)) for (b, t, r), a, a2 in zip(items, ad, ad_seed)}
# ---- R6 multiplier family
P("\n[R6] W' learning-rate multiplier (base lr 1.0): model minus W'=0 at the same base lr; Holm over 3 multipliers x 3 probes = 9 (episode-cluster p)")
items = [(nm, mu, t, contrast(mat(nm, "p0", t), mat("w0", "p0", t))) for nm, mu in (("canon", 0.01), ("canon_wp01", 0.1), ("canon_wp1", 1.0)) for t in TARGETS]
ad = holm([r["ep_p"] for *_, r in items]); ad_s = holm([r["seed_p"] for *_, r in items])
for (nm, mu, t, r), a, a2 in zip(items, ad, ad_s): show(f"x{mu:<5} - W'=0 [{t}]", r, f"Holm(episode)={a:.3g} Holm(splits)={a2:.3g}")
res["multiplier_lr1"] = {f"{mu}|{t}": dict(r, holm_episode=float(a), holm_splits=float(a2)) for (nm, mu, t, r), a, a2 in zip(items, ad, ad_s)}
P("   differences between multipliers (episode-cluster):")
for t in TARGETS:
    for a_, b_ in (("canon_wp1", "canon"), ("canon_wp1", "canon_wp01"), ("canon_wp01", "canon")):
        show(f"{a_} - {b_} [{t}]", contrast(mat(a_, "p0", t), mat(b_, "p0", t)))
P("\n[R6 secondary] base lr 0.3: multiplier 1 minus W'=0 (no Holm)")
for t in TARGETS: show(f"canon_wp1@0.3 - w0@0.3 [{t}]", contrast(mat("canon_wp1@lr0.3", "p0", t), mat("w0@lr0.3", "p0", t)))
# test MSE / median R2 / silhouette at the seed level (not decomposable by episode)
P("\n[R6] seed-level metrics of Table 3 for each multiplier (mean over 10 splits; from result.json)")
def rj(path): return json.load(open(f"{path}/result.json"))
for nm, path in (("W'=0 (lr1)", "experiments/signfix_rerun/seeds/w0_s{}"), ("x0.01 (canonical)", "experiments/signfix_rerun/seeds/canon_s{}"), ("x0.1", "experiments/tmlr_review/runs/reach/canon_wp01_s{}"), ("x1.0", "experiments/signfix_rerun/seeds/canon_wp1_s{}")):
    R = [rj(path.format(s)) for s in SEEDS]
    P(f"   {nm:18s} test MSE {np.mean([r['test_mse'] for r in R]):7.1f}  median R2 {np.mean([r['r2_median'] for r in R]):.3f}  test silhouette {np.mean([r['te_sil'] for r in R]):.3f}  sigma {np.mean([r['sigma_mean'] for r in R]):.3f}")
# ---- R5 shuffle
P("\n[R5] frame-shuffle diagnostic, reach (T=20): R^2 on shuffled test windows minus original; (a) probe fit on original embeddings, (b) probe refit on shuffled windows")
P("   relative embedding change (mean over splits) and mean R^2:")
for nm in ("canon_wp1", "canon_wp01", "canon", "w0", "canon_wp1@lr0.3", "w0@lr0.3", "gru_ae", "pca_win", "mlp_ae", "pca_frame"):
    rel = np.mean([float(Z(nm, s)["rel_change"]) for s in SEEDS]); row = []
    for t in TARGETS:
        o = np.nanmean(mat(nm, "p0", t).r2(ONES)); a = np.nanmean(mat(nm, "pa", t).r2(ONES)); b = np.nanmean(mat(nm, "pb", t).r2(ONES)); row.append(f"{t} {o:.3f}->{a:.3f}(a),{b:.3f}(b)")
    P(f"   {nm:16s} rel.change {rel:9.3g} | " + " | ".join(row))
fam = [(nm, t, contrast(mat(nm, "pa", t), mat(nm, "p0", t))) for nm in ("canon_wp1", "canon") for t in TARGETS]; ad = holm([r["ep_p"] for *_, r in fam])
P("   pre-registered D1/D2 (shuffled minus original, Holm over 2 models x 3 probes = 6, episode-cluster p):")
for (nm, t, r), a in zip(fam, ad): show(f"{nm}: shuffled - original [{t}]", r, f"Holm={a:.3g}")
res["shuffle_D"] = {f"{nm}|{t}": dict(r, holm_episode=float(a)) for (nm, t, r), a in zip(fam, ad)}
P("   other models (descriptive):")
for nm in ("canon_wp01", "canon_wp1@lr0.3", "gru_ae", "pca_win"):
    for t in TARGETS: show(f"{nm}: shuffled - original [{t}]", contrast(mat(nm, "pa", t), mat(nm, "p0", t)))
g = max(float(np.abs(Z(nm, s)["rel_change"])) for nm in ("w0", "w0@lr0.3", "mlp_ae", "pca_frame") for s in SEEDS)
P(f"[Gate] order-invariant models (W'=0, MLP-AE, frame PCA): max relative embedding change under shuffling {g:.1e} (must be < 1e-5)"); assert g < 1e-5
json.dump(res, open(f"{OUT}/reach_main.json", "w"), indent=1); open(f"{OUT}/reach_main.txt", "w").write("\n".join(lines))
