"""R2 reach: per-split (nested) learning-rate selection. For each split (seed) s and each model in {canon, w0} the learning rate is the grid value in {0.3, 1, 3} with the lowest final-epoch validation
MSE (result.json val_mse_final, measured on that split's own validation episodes, disjoint from its test episodes; PREREGISTRATION_17 R2). Baselines (PCA, MLP-AE, GRU-AE) keep their stored runs (no reach
re-selection was pre-registered for them). Headline contrasts are recomputed with the same episode-cluster bootstrap as rv_reach_analysis.py. Writes out/reach_nested.txt/json."""
import os, sys, json
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from rv_stats import holm, paired_seed_contrast
CACHE = "experiments/tmlr_review/cache/reach"; OUT = "experiments/tmlr_review/out"
OLDS, NEWR = "experiments/signfix_rerun/seeds", "experiments/tmlr_review/runs/reach"
SEEDS = list(range(1, 11)); TARGETS = ("phase", "reach_trend", "speed"); B = 10000
lines = []
def P(*a):
    lines.append(" ".join(str(x) for x in a)); print(lines[-1])
def Z(name, s): return np.load(f"{CACHE}/{name}_s{s}.npz")
EPS = sorted({int(e) for s in SEEDS for e in np.unique(Z("canon", s)["eid"])}); EPOS = {e: i for i, e in enumerate(EPS)}
GRID = {"canon": {0.3: ("canon@lr0.3", f"{NEWR}/canon_s%d_lr0.3"), 1.0: ("canon", f"{OLDS}/canon_s%d"), 3.0: ("canon@lr3", f"{NEWR}/canon_s%d_lr3")},
        "w0": {0.3: ("w0@lr0.3", f"{OLDS}/w0_s%d_lr03"), 1.0: ("w0", f"{OLDS}/w0_s%d"), 3.0: ("w0@lr3", f"{NEWR}/w0_s%d_lr3")}}


def val(path):
    r = json.load(open(path + "/result.json"))
    return np.inf if r.get("diverged") or not np.isfinite(r["val_mse_final"]) else float(r["val_mse_final"])


SEL = {m: {} for m in GRID}; TAB = {m: {} for m in GRID}
for m in GRID:
    for s in SEEDS:
        v = {lr: val(p % s) for lr, (_, p) in GRID[m].items()}; TAB[m][s] = v; SEL[m][s] = min(v, key=v.get)
P("[R2 reach] per-split validation-MSE selection (final-epoch val MSE on the split's validation episodes)")
for m in GRID:
    cnt = {lr: sum(SEL[m][s] == lr for s in SEEDS) for lr in GRID[m]}
    P(f"   {m:6s} selected lr counts {cnt}; mean val MSE by lr " + ", ".join(f"{lr}: {np.mean([TAB[m][s][lr] for s in SEEDS]):.1f}" for lr in GRID[m]))
    P("          per split: " + " ".join(f"s{s}->{SEL[m][s]}" for s in SEEDS))


class Mat:
    def __init__(self, namefn, key, target):
        n = len(SEEDS); m = len(EPS); self.N = np.zeros((n, m)); self.Sy = np.zeros((n, m)); self.Syy = np.zeros((n, m)); self.SSE = np.zeros((n, m))
        for si, s in enumerate(SEEDS):
            z = Z(namefn(s), s); eid = z["eid"]; y = z["y_" + target]; p = z[f"{key}_{target}"]
            for e in np.unique(eid):
                k = eid == e; j = EPOS[int(e)]; self.N[si, j] = k.sum(); self.Sy[si, j] = y[k].sum(); self.Syy[si, j] = (y[k] ** 2).sum(); self.SSE[si, j] = ((y[k] - p[k]) ** 2).sum()
    def r2(self, w):
        N = self.N @ w; sst = self.Syy @ w - (self.Sy @ w) ** 2 / N; return 1 - (self.SSE @ w) / sst


rngw = np.random.default_rng(0); W = np.stack([np.bincount(rngw.integers(0, len(EPS), len(EPS)), minlength=len(EPS)).astype(float) for _ in range(B)]); ONES = np.ones(len(EPS))
def contrast(A, Bm):
    dA, dB = A.r2(ONES), Bm.r2(ONES); d = dA - dB; sl = paired_seed_contrast(dA, dB)
    bs = np.array([np.mean(A.r2(w) - Bm.r2(w)) for w in W]); lo, hi = np.percentile(bs, [2.5, 97.5]); p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1.0 / B)
    return dict(mean=float(d.mean()), seed_ci=[sl[1], sl[2]], seed_p=sl[3], ep_ci=[float(lo), float(hi)], ep_p=float(p))
def show(lab, r, extra=""):
    P(f"   {lab:42s} {r['mean']:+.3f} | splits CI[{r['seed_ci'][0]:+.3f},{r['seed_ci'][1]:+.3f}] p={r['seed_p']:.3g} | episode CI[{r['ep_ci'][0]:+.3f},{r['ep_ci'][1]:+.3f}] p={r['ep_p']:.3g} {extra}")


sel = lambda m: (lambda s: GRID[m][SEL[m][s]][0])
fixed = lambda n: (lambda s: n)
res = {"selected": {m: {str(s): SEL[m][s] for s in SEEDS} for m in GRID}}
P("\n[R2 reach] probe R^2 (mean over 10 splits): fixed paper lr 1.0 vs per-split selected lr")
for m in GRID:
    for t in TARGETS:
        a = Mat(fixed(m), "p0", t).r2(ONES).mean(); b = Mat(sel(m), "p0", t).r2(ONES).mean(); P(f"   {m:6s} {t:12s} fixed {a:.3f}  selected {b:.3f}")
P("   test MSE: " + "; ".join(f"{m} fixed {np.mean([json.load(open(GRID[m][1.0][1] % s + '/result.json'))['test_mse'] for s in SEEDS]):.1f} selected {np.mean([json.load(open(GRID[m][SEL[m][s]][1] % s + '/result.json'))['test_mse'] for s in SEEDS]):.1f}" for m in GRID))
P("\n[R2 reach] selected canonical minus selected W'=0 (Holm over 3 probes, episode-cluster p) vs paper-protocol (fixed lr 1.0)")
fam = [(t, contrast(Mat(sel("canon"), "p0", t), Mat(sel("w0"), "p0", t))) for t in TARGETS]; ad = holm([r["ep_p"] for _, r in fam]); old = json.load(open(f"{OUT}/reach_main.json"))["canon_vs_w0"]
for (t, r), a in zip(fam, ad): show(f"selected canon - selected W'=0 [{t}]", r, f"Holm={a:.3g}  (fixed-lr: {old[t]['mean']:+.3f}, p={old[t]['ep_p']:.3g})")
res["canon_vs_w0"] = {t: dict(r, holm_episode=float(a)) for (t, r), a in zip(fam, ad)}
P("\n[R2 reach] selected canonical minus (stored-lr) baselines, Holm over 12")
items = [(b, t, contrast(Mat(sel("canon"), "p0", t), Mat(fixed(b), "p0", t))) for b in ("pca_win", "pca_frame", "mlp_ae", "gru_ae") for t in TARGETS]; ad = holm([r["ep_p"] for *_, r in items])
oldb = json.load(open(f"{OUT}/reach_main.json"))["canon_vs_baselines"]
for (b, t, r), a in zip(items, ad):
    o = oldb[f"{b}|{t}"]; flip = (np.sign(r["mean"]) != np.sign(o["mean"])); sg_new, sg_old = a < .05, o["holm_episode"] < .05
    show(f"selected canon - {b} [{t}]", r, f"Holm={a:.3g} (fixed: {o['mean']:+.3f}, Holm {o['holm_episode']:.3g}){' SIGN CHANGED' if flip else ''}{' SIGNIFICANCE CHANGED' if sg_new != sg_old else ''}")
res["canon_vs_baselines"] = {f"{b}|{t}": dict(r, holm_episode=float(a)) for (b, t, r), a in zip(items, ad)}
json.dump(res, open(f"{OUT}/reach_nested.json", "w"), indent=1); open(f"{OUT}/reach_nested.txt", "w").write("\n".join(lines))
