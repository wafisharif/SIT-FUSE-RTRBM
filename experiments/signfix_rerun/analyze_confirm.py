"""Analysis for notes/PREREGISTRATION_downstream_probes.md (Study C). Writes notes/RESULTS_downstream_probes.txt. Uses all available confirmatory seeds (6-15)."""
import json, glob, os, numpy as np
from scipy import stats
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM")
R = {}
for f in sorted(glob.glob("experiments/signfix_rerun/confirm/battery_s*.json")):
    d = json.load(open(f)); R[d["seed"]] = d
seeds = sorted(R); MAG = R[seeds[0]]["targets"]["magnitude"]; DIR = R[seeds[0]]["targets"]["direction"]
NAMES = list(R[seeds[0]]["res"]); out = []; P = out.append; rng = np.random.default_rng(0)
def fam(s, n, keys, c): return float(np.mean([R[s]["res"][n][k][c] for k in keys]))
def holm(ps):
    o = np.argsort(ps); m = len(ps); a = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, (m - k) * ps[i]); a[i] = min(1, run)
    return a
def contrast(n1, n2s, keys, c, label):
    rows = []
    for n2 in n2s:
        d = np.array([fam(s, n1, keys, c) - fam(s, n2, keys, c) for s in seeds]); bs = np.percentile(rng.choice(d, (20000, len(d))).mean(1), [2.5, 97.5])
        try: w = stats.wilcoxon(d).pvalue
        except ValueError: w = 1.0
        rows.append((n2, d.mean(), bs[0], bs[1], stats.ttest_1samp(d, 0).pvalue, w, d.mean() / (d.std(ddof=1) + 1e-12)))
    adj = holm([r[4] for r in rows]); P(f"  [{label}] {n1} minus X, family mean R2 ({c}); Holm over {len(rows)}")
    for r, pa in zip(rows, adj): P(f"    {n1} - {r[0]:14} d={r[1]:+.3f} CI[{r[2]:+.3f},{r[3]:+.3f}] p_t={r[4]:.3g} p_w={r[5]:.3g} dz={r[6]:+.2f} holm={pa:.3g}")
    return rows, adj
P(f"CONFIRMATORY Study C: seeds {seeds} (n={len(seeds)}); linear ridge probes; family mean test R2 (mean ± sd over seeds).")
for fname, keys in (("MAGNITUDE family (8 targets)", MAG), ("DIRECTION family (5 targets)", DIR)):
    P("=" * 100); P(fname)
    P(f"{'encoder':16}{'F (full labels)':>20}{'L (10 episodes)':>20}{'N (noise sd .5)':>20}")
    for n in NAMES:
        P(f"{n:16}" + "".join(f"{np.mean([fam(s, n, keys, c) for s in seeds]):>12.3f}±{np.std([fam(s, n, keys, c) for s in seeds], ddof=1):<6.3f}" for c in ("F", "L", "N")))
P("=" * 100); P("PRE-REGISTERED TESTS")
res = {}
for c in ("F", "L", "N"): res[c] = contrast("canon", ["pca_frame", "pca_win", "mlp_ae", "gru_ae"], MAG, c, f"H-A {c}")
ok = all(((r[1] > 0) & (a < 0.05) & (r[2] > 0)).all() if False else all((row[1] > 0 and row[2] > 0 and pa < 0.05) for row, pa in zip(*res[c])) for c in res)
P(f"  H-A accepted (all 4 contrasts, all 3 conditions, Holm p<.05, CI>0): {ok}")
contrast("canon", ["bern", "gfix"], MAG, "F", "H-B"); contrast("canon", ["w0", "canon_wp1"], MAG, "F", "H-C")
for c in ("L", "N"): contrast("canon", ["w0", "canon_wp1"], MAG, c, "H-C")
P("  Counter-family (direction), canon minus learned baselines:")
for c in ("F", "L", "N"): contrast("canon", ["pca_frame", "pca_win", "mlp_ae", "gru_ae"], DIR, c, f"DIR {c}")
P("=" * 100); P("LIMITS (descriptive): controls and nonlinear probes")
for c in ("F", "L", "N"): P(f"  {c}: canon {np.mean([fam(s,'canon',MAG,c) for s in seeds]):.3f} | rawabs {np.mean([fam(s,'rawabs',MAG,c) for s in seeds]):.3f} | rawmean {np.mean([fam(s,'rawmean',MAG,c) for s in seeds]):.3f} | rand_sig {np.mean([fam(s,'rand_sig',MAG,c) for s in seeds]):.3f} | untrained_rbm {np.mean([fam(s,'untrained_rbm',MAG,c) for s in seeds]):.3f}")
RFK = ["speed", "kinetic", "pos_range", "act_energy"]
P("  RandomForest probe, mean R2 over speed/kinetic/pos_range/act_energy:")
for cond in ("rfL", "rfF"):
    P("   " + cond + ": " + " | ".join(f"{n} {np.mean([np.mean([R[s]['res'][n][k][cond] for k in RFK]) for s in seeds]):.3f}" for n in ("canon", "rawmean", "pca_win", "mlp_ae")))
    d = np.array([np.mean([R[s]['res']['canon'][k][cond] for k in RFK]) - np.mean([R[s]['res']['rawmean'][k][cond] for k in RFK]) for s in seeds])
    P(f"   canon - rawmean ({cond}): d={d.mean():+.3f} CI[{np.percentile(rng.choice(d,(20000,len(d))).mean(1),2.5):+.3f},{np.percentile(rng.choice(d,(20000,len(d))).mean(1),97.5):+.3f}] p_t={stats.ttest_1samp(d,0).pvalue:.3g}")
open("notes/RESULTS_downstream_probes.txt", "w").write("\n".join(out)); print("\n".join(out))
