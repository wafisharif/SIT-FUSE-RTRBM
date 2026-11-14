"""Paired contrasts: raw summary-statistics baseline (statfeat) minus canonical RTRBM (canon_wp1), same ten subject-level splits per cohort
(cohort 1 = seeds 11-20, cohort 2 = seeds 1-10, as in the paper's Table 4). Holm over the four contrasts. Writes notes/RESULTS_statfeat.txt"""
import os, json, numpy as np
from scipy import stats
os.chdir(os.environ.get("REPO", "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM")); rb = np.random.default_rng(0); out = []; rows = []
for D, seeds, name in (("imu", range(11, 21), "cohort 1"), ("imu_bai", range(1, 11), "cohort 2")):
    R = lambda m, k: np.array([json.load(open(f"experiments/signfix_rerun/{D}/{m}_s{s}/prereg_metrics.json"))[k] for s in seeds])
    for k in ("lin", "rf"):
        a, b = R("statfeat", k), R("canon_wp1", k); d = a - b; bs = [rb.choice(d, len(d)).mean() for _ in range(5000)]
        rows.append((name, k, a.mean(), a.std(ddof=1), b.mean(), d.mean(), *np.percentile(bs, [2.5, 97.5]), stats.ttest_1samp(d, 0).pvalue))
ps = np.array([r[-1] for r in rows]); o = np.argsort(ps); adj = np.zeros(4); run = 0
for r_, i in enumerate(o): run = max(run, min(1, (4 - r_) * ps[i])); adj[i] = run
for r, h in zip(rows, adj): out.append(f"{r[0]} {r[1]:3s}: stats {r[2]:.3f} (sd {r[3]:.3f}) | RTRBM {r[4]:.3f} | diff {r[5]:+.3f} CI[{r[6]:+.3f},{r[7]:+.3f}] p={r[8]:.3g} Holm={h:.3g}")
open("notes/RESULTS_statfeat.txt", "w").write("\n".join(out)); print("\n".join(out))
