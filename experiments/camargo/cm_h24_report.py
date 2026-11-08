import json
import os

import numpy as np
from scipy import stats

INP = os.environ.get("INP", "P")
d = json.load(open("h24.json" if INP == "P" else f"h24_{INP}.json"))
seeds = sorted(d, key=int)
TS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29]
rng = np.random.RandomState(0)
R = {m: np.array([d[s]["r2"][m] for s in seeds]) for m in ("canon_wp1", "w0", "canon")}
print(f"input {INP}: mean test R2 by time step (10 splits)")
print("t      " + " ".join(f"{t:6d}" for t in TS))
for m in R:
    print(f"{m:10s}" + " ".join(f"{v:6.3f}" for v in R[m].mean(0)))
gain = R["canon_wp1"] - R["w0"]
print(f"{'gain wp1-w0':10s}" + " ".join(f"{v:+6.3f}" for v in gain.mean(0)))
gc = R["canon"] - R["w0"]
print(f"{'gain canon':10s}" + " ".join(f"{v:+6.3f}" for v in gc.mean(0)))


def rho_test(g):
    rho = np.array([stats.spearmanr(TS, row)[0] for row in g])
    bs = [rho[rng.randint(0, len(rho), len(rho))].mean() for _ in range(10000)]
    return rho, rho.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), stats.ttest_1samp(rho, 0).pvalue


for lab, g in (("H24 gain(wp1-w0) vs t", gain), ("descriptive canon-w0 vs t", gc)):
    rho, m, lo, hi, p = rho_test(g)
    print(f"\n{lab}: per-split Spearman rho {np.round(rho, 2)}  mean {m:+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.4g}")
x = gain[:, -1] - gain[:, 0]
print(f"gain(t=29) - gain(t=2): {x.mean():+.3f} [{np.percentile([x[rng.randint(0,10,10)].mean() for _ in range(10000)],2.5):+.3f}, {np.percentile([x[rng.randint(0,10,10)].mean() for _ in range(10000)],97.5):+.3f}] (descriptive)")
print("gain at t=2 : %+.3f   gain at t=29: %+.3f" % (gain[:, 0].mean(), gain[:, -1].mean()))
