"""Study H analysis per notes/PREREGISTRATION_prediction_objective.md. Output: notes/RESULTS_prediction_objective.txt"""
import json, os, numpy as np
from scipy import stats
R = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; D = f"{R}/experiments/signfix_rerun/predH"; SEEDS = range(1, 11)
CELL = {"R0": "predR", "N0": "predN", "R1": "predR", "N1": "predN"}
def load(c, s, suf=None):
    p = f"{D}/{CELL[c]}_s{s}_{suf or c}/result.json"
    return json.load(open(p)) if os.path.exists(p) else None
def get(r, k):
    if r is None or r.get("diverged"): return np.nan
    return r["probe_r2"][k[6:]] if k.startswith("probe_") else r[k]
V = {c: {s: load(c, s) for s in SEEDS} for c in CELL}
div = {c: [s for s in SEEDS if V[c][s] is None or V[c][s].get("diverged")] for c in CELL}
def vec(c, k): return np.array([get(V[c][s], k) for s in SEEDS])
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * ps[j]); adj[j] = min(1, run)
    return adj
def contrast(d):
    d = d[~np.isnan(d)]; n = len(d)
    if n < 3: return dict(n=n, mean=np.nan, p=np.nan, lo=np.nan, hi=np.nan)
    t = stats.ttest_1samp(d, 0); rng = np.random.RandomState(0); bs = [rng.choice(d, n).mean() for _ in range(10000)]
    return dict(n=n, mean=d.mean(), p=float(t.pvalue), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5))
out = []; P = lambda s="": out.append(s)
P("Study H results (pre-registered: notes/PREREGISTRATION_prediction_objective.md). Reach data, seeds 1-10, lr 0.3, LAM=1 for R1/N1.")
P(f"Complete runs per cell: " + ", ".join(f"{c}={sum(V[c][s] is not None for s in SEEDS)}" for c in CELL) + " ; diverged/missing seeds: " + str({c: v for c, v in div.items() if v}))
P("\nCell means +- sd (n seeds)")
for k in ["pred_skill", "test_mse", "probe_reach_trend", "probe_vel_change", "tv_sil", "nmi_phase", "r2_median", "sigma_mean"]:
    P(f"  {k:18s} " + "  ".join(f"{c}={np.nanmean(vec(c,k)):.3f}±{np.nanstd(vec(c,k)):.3f}" for c in CELL))
P("\nReference predictors on the same test windows (t>=5; identical across cells, from R1 runs): "
  + ", ".join(f"{k}={np.nanmean([get(V['R1'][s], k) for s in SEEDS]):.3f}" for k in ["ref_mean_skill", "ref_persistence_skill", "ref_ar1_ridge_skill", "ref_ar5_ridge_skill"]))
P("  R1 pred_skill minus persistence (paired): " + str({k: round(v, 4) if isinstance(v, float) else v for k, v in contrast(vec("R1", "pred_skill") - vec("R1", "ref_persistence_skill")).items()}))
P("  N1 pred_skill minus persistence (paired): " + str({k: round(v, 4) if isinstance(v, float) else v for k, v in contrast(vec("N1", "pred_skill") - vec("N1", "ref_persistence_skill")).items()}))
fmt = lambda c: f"mean={c['mean']:+.4f} CI[{c['lo']:+.4f},{c['hi']:+.4f}] p={c['p']:.4g} n={c['n']}"
P("\nPREDICTION FAMILY (pred_skill), Holm over 3")
H = {"H-H1 R1-N1": vec("R1", "pred_skill") - vec("N1", "pred_skill"), "H-H2 R1-R0": vec("R1", "pred_skill") - vec("R0", "pred_skill"),
     "H-H3 (R1-N1)-(R0-N0)": (vec("R1", "pred_skill") - vec("N1", "pred_skill")) - (vec("R0", "pred_skill") - vec("N0", "pred_skill"))}
cs = {k: contrast(v) for k, v in H.items()}; adj = holm(np.array([c["p"] for c in cs.values()]))
for (k, c), a in zip(cs.items(), adj): P(f"  {k:24s} {fmt(c)} holm={a:.4g} CLAIM(one-sided >0)={bool(a < .05 and c['lo'] > 0)}")
P("  (two-sided p-values; direction of each effect given by the sign of the mean. H-H1 claim requires mean>0, Holm<.05, CI>0.)")
P("\nCLUSTERING FAMILY, R1-N1 on order-sensitive probe R2, Holm over 2")
H4 = {k: vec("R1", k) - vec("N1", k) for k in ["probe_reach_trend", "probe_vel_change"]}
c4 = {k: contrast(v) for k, v in H4.items()}; a4 = holm(np.array([c["p"] for c in c4.values()]))
for (k, c), a in zip(c4.items(), a4): P(f"  H-H4 {k:20s} {fmt(c)} holm={a:.4g} CLAIM={bool(a < .05 and c['lo'] > 0)}")
P("\nSECONDARY (no claims, unadjusted): R1-N1 and R1-R0 and R0-N0 on all metrics")
for k in ["pred_skill", "test_mse", "tv_sil", "nmi_phase", "r2_median"] + [f"probe_{x}" for x in ["phase", "reach_mean", "reach_trend", "speed", "vel_change", "vel_dir", "qvel_last"]]:
    P(f"  {k:18s} R1-N1 {fmt(contrast(vec('R1',k)-vec('N1',k)))}\n  {'':18s} R1-R0 {fmt(contrast(vec('R1',k)-vec('R0',k)))}\n  {'':18s} R0-N0 {fmt(contrast(vec('R0',k)-vec('N0',k)))}")
# replication check vs Study F canon_wp1 lr0.3 (same code path minus pred module)
f1 = {}
for s in SEEDS:
    p = f"{R}/experiments/signfix_rerun/seeds/canon_wp1_s{s}_lr03/result.json"
    if os.path.exists(p): f1[s] = json.load(open(p))
if f1:
    P("\nREPLICATION CHECK: R0 vs Study F canon_wp1 (lr 0.3), same seeds (expected near-identical; differences = RNG/implementation path)")
    for k, g in (("test_mse", lambda r: r["test_mse"]), ("pred_skill", lambda r: r.get("pred_skill", np.nan)), ("probe_reach_trend", lambda r: r["probe_r2"]["reach_trend"]), ("tv_sil", lambda r: r["tv_sil"])):
        a = np.array([get(V["R0"][s], k) for s in f1]); b = np.array([g(f1[s]) for s in f1]); P(f"  {k:18s} R0 mean={np.nanmean(a):.3f}  F1 mean={np.nanmean(b):.3f}  mean|diff|={np.nanmean(np.abs(a-b)):.3f}")
# sensitivity (report only)
P("\nSENSITIVITY LAM (report only; seeds 1-5; LAM=0 and 1 are the main-study runs on the same seeds). Cells: pred_skill | tv_sil | probe_speed | probe_vel_change")
def sens(c, s, lam):
    suf = {"0": f"{c}0", "1": f"{c}1"}.get(lam, f"{c}L{lam}")
    p = f"{D}/pred{c}_s{s}_{suf}/result.json"
    return json.load(open(p)) if os.path.exists(p) else None
for lam in ("0", "0.1", "1", "10"):
    row = {}
    for c in ("R", "N"):
        rs = [sens(c, s, lam) for s in range(1, 6)]; rs = [r for r in rs if r and not r.get("diverged")]
        row[c] = (len(rs), np.mean([r["pred_skill"] for r in rs]), np.mean([r["tv_sil"] for r in rs]), np.mean([r["probe_r2"]["speed"] for r in rs]), np.mean([r["probe_r2"]["vel_change"] for r in rs]))
    P(f"  LAM={lam:4s} " + "   ".join(f"{c}(n={v[0]}): {v[1]:.3f}|{v[2]:.3f}|{v[3]:.3f}|{v[4]:.3f}" for c, v in row.items()))
    d = [sens("R", s, lam)["pred_skill"] - sens("N", s, lam)["pred_skill"] for s in range(1, 6) if sens("R", s, lam) and sens("N", s, lam)]
    P(f"            R-N pred_skill per seed: " + ", ".join(f"{x:+.3f}" for x in d) + f"  (R<N in {sum(x<0 for x in d)}/{len(d)} seeds)")
open(f"{R}/notes/RESULTS_prediction_objective.txt", "w").write("\n".join(out)); print("\n".join(out))
