"""PREREGISTRATION_20 analysis: learned variance versus recurrence, 2x2 (canon, w0 stored; fv, fv_w0 new = same configs with sigma frozen at 1).
Contrasts: V1 canon - fv, V0 w0 - fv_w0, R1 fv - fv_w0, reference R0 canon - w0, interaction (canon - fv) - (w0 - fv_w0) descriptive.
Reach probes: episode-cluster bootstrap exactly as rv_reach_analysis.py (code copied: Mat, shared resamples W, seed 0, 10,000). Gait probes: subject-level inference of rv_stats as rv_r19_gait.py.
Each contrast is its own Holm family over the probes of a dataset. Reconstruction / silhouette: paired over splits, bootstrap CI over splits (10,000, seed 0), descriptive.
Gait descriptive: fv and fv_w0 minus each learned baseline (Holm over 4 per probe and cohort). Writes out/r20_variance.txt / .json"""
import os, sys, json
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from rv_stats import holm, Appearances, subject_diffs, subject_inference
OUT = "experiments/tmlr_review/out"; B = 10000; lines = []; res = {}
def P(x=""): lines.append(x); print(x)
RUNDIR = {"reach": {"canon": "experiments/signfix_rerun/seeds/canon_s{s}", "w0": "experiments/signfix_rerun/seeds/w0_s{s}", "fv": "experiments/tmlr_review/runs/reach/canon_s{s}_fv", "fv_w0": "experiments/tmlr_review/runs/reach/w0_s{s}_fv"},
          "c1": {"canon": "experiments/signfix_rerun/imu/canon_s{s}", "w0": "experiments/signfix_rerun/imu/w0_s{s}", "fv": "experiments/tmlr_review/runs/c1/canon_s{s}_fv", "fv_w0": "experiments/tmlr_review/runs/c1/w0_s{s}_fv"},
          "c2": {"canon": "experiments/signfix_rerun/imu_bai/canon_s{s}", "w0": "experiments/signfix_rerun/imu_bai/w0_s{s}", "fv": "experiments/tmlr_review/runs/c2/canon_s{s}_fv", "fv_w0": "experiments/tmlr_review/runs/c2/w0_s{s}_fv"}}
SEEDS = {"reach": list(range(1, 11)), "c1": list(range(11, 21)), "c2": list(range(1, 11))}
CONTRASTS = [("V1 learned - fixed variance, with recurrence (canon - fv)", "canon", "fv"), ("V0 learned - fixed variance, without recurrence (w0 - fv_w0)", "w0", "fv_w0"),
             ("R1 recurrence under fixed variance (fv - fv_w0)", "fv", "fv_w0"), ("R0 recurrence under learned variance (canon - w0), reference", "canon", "w0")]
NAME = {"canon": "learned var., W' x0.01", "w0": "learned var., W'=0", "fv": "fixed var., W' x0.01", "fv_w0": "fixed var., W'=0"}

def split_boot(d, seed=0):
    rng = np.random.default_rng(seed); bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]); return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def recon_block(ds, metrics):
    rj = {m: [json.load(open(RUNDIR[ds][m].format(s=s) + "/result.json")) for s in SEEDS[ds]] for m in NAME}
    P("  split-level means (SD over splits):")
    out = {}
    for key, lab in metrics:
        vals = {m: np.array([float(r[key]) for r in rj[m]]) for m in NAME}
        P(f"    {lab:16s} " + " | ".join(f"{NAME[m]} {vals[m].mean():.3f} ({vals[m].std(ddof=1):.3f})" for m in NAME))
        for lab_c, a, b in CONTRASTS:
            mu, lo, hi = split_boot(vals[a] - vals[b]); out[f"{key}|{a}-{b}"] = [mu, lo, hi]
            P(f"      {lab:14s} {a:6s} - {b:6s} {mu:+.4f} CI[{lo:+.4f},{hi:+.4f}]")
        i = (vals["canon"] - vals["fv"]) - (vals["w0"] - vals["fv_w0"]); mu, lo, hi = split_boot(i); out[f"{key}|interaction"] = [mu, lo, hi]
        P(f"      {lab:14s} interaction    {mu:+.4f} CI[{lo:+.4f},{hi:+.4f}]")
        out[f"{key}|means"] = {m: [float(vals[m].mean()), float(vals[m].std(ddof=1))] for m in NAME}
    return out

# ===================== REACH =====================
P("=" * 110); P("REACH (seeds 1-10)")
CR = "experiments/tmlr_review/cache/reach"; TARGETS = ("phase", "reach_trend", "speed"); RS = SEEDS["reach"]
CK = {"canon": "canon", "w0": "w0", "fv": "fv", "fv_w0": "fv_w0"}
Z = lambda n, s: np.load(f"{CR}/{n}_s{s}.npz")
EPS = sorted({int(e) for s in RS for e in np.unique(Z("canon", s)["eid"])}); EPOS = {e: i for i, e in enumerate(EPS)}
class Mat:  # copied from rv_reach_analysis.py
    def __init__(self, name, key, target):
        n = len(RS); m = len(EPS); self.N = np.zeros((n, m)); self.Sy = np.zeros((n, m)); self.Syy = np.zeros((n, m)); self.SSE = np.zeros((n, m))
        for si, s in enumerate(RS):
            z = Z(name, s); eid = z["eid"]; y = z["y_" + target]; p = z[f"{key}_{target}"]
            for e in np.unique(eid):
                k = eid == e; j = EPOS[int(e)]; self.N[si, j] = k.sum(); self.Sy[si, j] = y[k].sum(); self.Syy[si, j] = (y[k] ** 2).sum(); self.SSE[si, j] = ((y[k] - p[k]) ** 2).sum()
    def r2(self, w):
        N = self.N @ w; ok = N > 0; sst = self.Syy @ w - (self.Sy @ w) ** 2 / np.where(ok, N, 1); sse = self.SSE @ w
        out = np.full(len(N), np.nan); out[ok] = 1 - sse[ok] / sst[ok]; return out
rngw = np.random.default_rng(0); W = np.stack([np.bincount(rngw.integers(0, len(EPS), len(EPS)), minlength=len(EPS)).astype(float) for _ in range(B)]); ONES = np.ones(len(EPS))
M = {(m, t): Mat(CK[m], "p0", t) for m in NAME for t in TARGETS}
def ep_combo(coefs, t):
    """episode-cluster bootstrap of mean over splits of sum_m coef_m * R2_m."""
    est = np.nanmean(sum(c * M[(m, t)].r2(ONES) for m, c in coefs.items()))
    bs = np.array([np.nanmean(sum(c * M[(m, t)].r2(w) for m, c in coefs.items())) for w in W])
    lo, hi = np.percentile(bs, [2.5, 97.5]); p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1.0 / B); return float(est), float(lo), float(hi), float(p)
# gate: canon / w0 probe means reproduce the paper (Table 2), fv rows reproduce their result.json probe_r2
PAPER = {"canon": dict(phase=.786, reach_trend=.365, speed=.790), "w0": dict(phase=.779, reach_trend=.376, speed=.825)}
for m in ("canon", "w0"):
    for t in TARGETS: assert round(float(np.nanmean(M[(m, t)].r2(ONES))), 3) == PAPER[m][t], (m, t)
for m in ("fv", "fv_w0"):
    for t in TARGETS:
        stored = np.mean([json.load(open(RUNDIR["reach"][m].format(s=s) + "/result.json"))["probe_r2"][t] for s in RS]); mine = float(np.nanmean(M[(m, t)].r2(ONES)))
        assert abs(stored - mine) < 1e-4, (m, t, stored, mine)
P("  [gate] canon / W'=0 probe means equal the paper's Table 2; fv / fv_w0 probe means equal their stored result.json values")
P("  probe R^2, mean over splits:")
for m in NAME: P(f"    {NAME[m]:24s} " + "  ".join(f"{t} {np.nanmean(M[(m, t)].r2(ONES)):.3f}" for t in TARGETS))
res["reach"] = {"probe_means": {m: {t: float(np.nanmean(M[(m, t)].r2(ONES))) for t in TARGETS} for m in NAME}}
for lab, a, b in CONTRASTS:
    rows = [(t, ep_combo({a: 1, b: -1}, t)) for t in TARGETS]; adj = holm([r[1][3] for r in rows]); P(f"  {lab} (episode-cluster, Holm over 3 probes)")
    for (t, (mu, lo, hi, p)), h in zip(rows, adj): P(f"      {t:11s} {mu:+.3f} CI[{lo:+.3f},{hi:+.3f}] p={p:.4g} Holm={h:.4g}"); res["reach"][f"{a}-{b}|{t}"] = dict(mean=mu, lo=lo, hi=hi, p=p, holm=float(h))
P("  interaction (canon - fv) - (w0 - fv_w0), descriptive (episode-cluster)")
for t in TARGETS:
    mu, lo, hi, p = ep_combo({"canon": 1, "fv": -1, "w0": -1, "fv_w0": 1}, t); P(f"      {t:11s} {mu:+.3f} CI[{lo:+.3f},{hi:+.3f}] p={p:.4g}"); res["reach"][f"interaction|{t}"] = dict(mean=mu, lo=lo, hi=hi, p=p)
res["reach"]["recon"] = recon_block("reach", [("test_mse", "test MSE"), ("r2_median", "median R^2"), ("te_sil", "test silhouette")])

# ===================== GAIT =====================
CG = "experiments/tmlr_review/cache"; GK = {"canon": "canon_s{s}", "w0": "w0_s{s}", "fv": "canon_s{s}_fv", "fv_w0": "w0_s{s}_fv"}
BL = ("pca_frame", "pca_win", "mlp_ae", "gru_ae"); PR = ("lin", "rf")
for c, title in (("c1", "GAIT COHORT 1 (splits 11-20)"), ("c2", "GAIT COHORT 2 (splits 1-10)")):
    P("=" * 110); P(title); S = SEEDS[c]
    ref = {s: np.load(f"{CG}/{c}/canon_s{s}.npz")["te_subj"] for s in S}
    def app(fmt, pr):
        n, cor = {}, {}
        for s in S:
            z = np.load(f"{CG}/{c}/{fmt.format(s=s)}.npz"); assert np.array_equal(z["te_subj"], ref[s]), (c, fmt, s)
            u = np.unique(z["te_subj"]); n[s] = {int(j): int((z["te_subj"] == j).sum()) for j in u}; cor[s] = {int(j): int(z["correct_" + pr][z["te_subj"] == j].sum()) for j in u}
        return Appearances(n, cor)
    keys = {**GK, **{b: b + "_s{s}" for b in BL}}
    A = {(m, pr): app(keys[m], pr) for m in keys for pr in PR}
    acc = lambda m, pr: np.array([np.load(f"{CG}/{c}/{keys[m].format(s=s)}.npz")["correct_" + pr].mean() for s in S])
    # gate: stored canon / w0 accuracies equal the values reported in the paper (r19_gait.json)
    G19 = json.load(open(f"{OUT}/r19_gait.json"))
    for m in ("canon", "w0"):
        for pr in PR: assert abs(acc(m, pr).mean() - G19[c]["split"][m][pr][0]) < 1e-12
    P("  [gate] stored canon / W'=0 split accuracies equal r19_gait.json (paper Table 5)")
    P("  split-level accuracy, mean (SD over splits):")
    res[c] = {"acc": {}}
    for m in NAME:
        P(f"    {NAME[m]:24s} linear {acc(m, 'lin').mean():.3f} ({acc(m, 'lin').std(ddof=1):.3f})   RF {acc(m, 'rf').mean():.3f} ({acc(m, 'rf').std(ddof=1):.3f})")
        res[c]["acc"][m] = {pr: [float(acc(m, pr).mean()), float(acc(m, pr).std(ddof=1))] for pr in PR}
    for lab, a, b in CONTRASTS:
        rows = [(pr, subject_inference(subject_diffs(A[(a, pr)], A[(b, pr)])[1])) for pr in PR]; adj = holm([r[1]["p"] for r in rows]); P(f"  {lab} (subject level, Holm over 2 probes)")
        for (pr, inf), h in zip(rows, adj): P(f"      {pr:3s} {inf['mean']:+.3f} CI[{inf['lo']:+.3f},{inf['hi']:+.3f}] perm p={inf['p']:.4g} Holm={h:.4g}  (positive in {inf['share_pos']*100:.0f}% of {inf['n']} subjects)"); res[c][f"{a}-{b}|{pr}"] = dict(inf, holm=float(h))
    P("  interaction (canon - fv) - (w0 - fv_w0), descriptive (subject level)")
    for pr in PR:
        d1 = subject_diffs(A[("canon", pr)], A[("fv", pr)]); d0 = subject_diffs(A[("w0", pr)], A[("fv_w0", pr)]); assert d1[0] == d0[0]
        inf = subject_inference(d1[1] - d0[1]); P(f"      {pr:3s} {inf['mean']:+.3f} CI[{inf['lo']:+.3f},{inf['hi']:+.3f}] perm p={inf['p']:.4g}"); res[c][f"interaction|{pr}"] = inf
    P("  descriptive: fixed-variance models minus each learned baseline (subject level, Holm over 4 per probe)")
    for m in ("fv", "fv_w0"):
        for pr in PR:
            rows = [(b, subject_inference(subject_diffs(A[(m, pr)], A[(b, pr)])[1])) for b in BL]; adj = holm([r[1]["p"] for r in rows])
            P(f"      {NAME[m]:24s} {pr:3s} " + " | ".join(f"{b} {inf['mean']:+.3f} (Holm {h:.3g})" for (b, inf), h in zip(rows, adj)))
            res[c][f"{m}_vs_baselines|{pr}"] = {b: dict(inf, holm=float(h)) for (b, inf), h in zip(rows, adj)}
    res[c]["recon"] = recon_block(c, [("test_mse", "test MSE"), ("r2_median", "median R^2")])
json.dump(res, open(f"{OUT}/r20_variance.json", "w"), indent=1, default=float); open(f"{OUT}/r20_variance.txt", "w").write("\n".join(lines))
