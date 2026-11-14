"""Study F analysis exactly as in notes/PREREGISTRATION_reach_fullrecurrence.md. Writes notes/RESULTS_reach_fullrecurrence.txt"""
import json, numpy as np, os
from scipy import stats
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"); S = "experiments/signfix_rerun/seeds"; rb = np.random.default_rng(0); out = []; P = lambda *a: out.append(" ".join(str(x) for x in a))
def load(m, suf):
    R = {}
    for s in range(1, 11):
        f = f"{S}/{m}_s{s}{suf}/result.json"
        if os.path.exists(f): R[s] = json.load(open(f))
    return R
F1, F0, C = load("canon_wp1", "_lr03"), load("w0", "_lr03"), load("canon", "")
P("diverged:", [k for k, r in {**{('F1', k): v for k, v in F1.items()}, **{('F0', k): v for k, v in F0.items()}}.items() if r.get("diverged")])
def val(r, k):
    try: return r["probe_r2"][k[6:]] if k.startswith("probe_") else r[k]
    except KeyError: return float("nan")
def contrast(A, B, k):
    ss = sorted(set(A) & set(B)); d = np.array([val(A[s], k) - val(B[s], k) for s in ss]); d = d[~np.isnan(d)]; ss = list(range(len(d))); bs = [rb.choice(d, len(d)).mean() for _ in range(5000)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), stats.ttest_1samp(d, 0).pvalue, len(ss)
def holm(ps):
    o = np.argsort(ps); adj = np.zeros(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
keys_all = ["pred_skill", "probe_reach_trend", "probe_vel_change", "probe_phase", "probe_reach_mean", "probe_speed", "probe_vel_dir", "probe_qvel_last", "test_mse", "tv_sil", "nmi_phase", "r2_median"]
P("Means (n=%d F1 canon_wp1@0.3, n=%d F0 w0@0.3, n=%d canon@val-lr)" % (len(F1), len(F0), len(C)))
for k in keys_all:
    f = lambda R: np.nanmean([val(r, k) for r in R.values()]) if R else float("nan")
    P(f"  {k:18s} F1={f(F1):9.3f}  F0={f(F0):9.3f}  canon={f(C):9.3f}")
P("PRIMARY H-F1 (F1 - F0, Holm over 3 order-sensitive outcomes)")
res = [contrast(F1, F0, k) for k in keys_all[:3]]; ad = holm([r[3] for r in res]); ok = 0
for k, r, a in zip(keys_all[:3], res, ad): P(f"   {k:18s} d={r[0]:+.4f} CI[{r[1]:+.4f},{r[2]:+.4f}] p_t={r[3]:.3g} holm={a:.3g} n={r[4]}"); ok += (a < 0.05 and r[1] > 0)
P("   n of 3 passing (Holm<.05 and CI>0):", ok, "->", {3: "SUPPORTED", 0: "NOT SUPPORTED"}.get(ok, "PARTIAL"))
P("SECONDARY (no claims, unadjusted) F1 - F0:")
for k in keys_all[3:]: r = contrast(F1, F0, k); P(f"   {k:18s} d={r[0]:+.4f} CI[{r[1]:+.4f},{r[2]:+.4f}] p_t={r[3]:.3g}")
P("SECONDARY F1 - canon(existing):")
for k in keys_all: r = contrast(F1, C, k); P(f"   {k:18s} d={r[0]:+.4f} CI[{r[1]:+.4f},{r[2]:+.4f}] p_t={r[3]:.3g} n={r[4]}")
open("notes/RESULTS_reach_fullrecurrence.txt", "w").write("\n".join(out)); print("\n".join(out))
