import json
import os
import sys
import numpy as np
from scipy import stats

INP = os.environ.get("INP", "P")
d = json.load(open("h21.json" if INP == "P" else f"h21_{INP}.json"))
seeds = sorted(d, key=int)
assert len(seeds) == 10, len(seeds)
ALPHA = float(os.environ.get("ALPHA", 0.05 / 3))
rng = np.random.RandomState(0)


def get(emb, key):
    return np.array([d[s]["emb"][emb][key] for s in seeds])


def paired(a, b):
    x = a - b
    bs = [x[rng.randint(0, len(x), len(x))].mean() for _ in range(10000)]
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), stats.ttest_1samp(x, 0).pvalue


def holm(ps):
    o = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1, run)
    return adj


def table(title, contrasts, key):
    print(f"\n{title}")
    rows = [paired(get(a, key), get(b, key)) for a, b in contrasts]
    adj = holm([r[3] for r in rows])
    for (a, b), r, p in zip(contrasts, rows, adj):
        print(f"  {a:>16s} - {b:<16s} {r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]  p={r[3]:.4g} Holm={p:.4g}  {'PASS' if p < ALPHA and r[1] > 0 else '----'}")
    return rows, adj


print("Mean test R2 (sin/cos phase), 10 splits")
names = list(d[seeds[0]]["emb"])
print(f"{'embedding':18s} {'all-modes':>10s} {'cross L/T->R/S':>15s} {'MAE all':>8s} {'MAE cross':>10s}")
for n in names:
    print(f"{n:18s} {get(n,'all_r2').mean():10.3f} {get(n,'cross_r2').mean():15.3f} {get(n,'all_mae').mean():8.1f} {get(n,'cross_mae').mean():10.1f}")

table("H21: canon_wp1:last vs w0:last (all modes)", [("canon_wp1:last", "w0:last")], "all_r2")
best = max(["canon_wp1:last", "w0:last"], key=lambda n: get(n, "all_r2").mean())
print(f"\nH22 best RBM variant by mean R2: {best}")
con = [(a, b) for a in ("canon_wp1:last", "w0:last") for b in ("pca_win", "mlp_ae", "gru_ae")]
rows = [paired(get(a, "all_r2"), get(b, "all_r2")) for a, b in con]
adj = holm([r[3] for r in rows])
for (a, b), r, p in zip(con, rows, adj):
    print(f"  {a:>16s} - {b:<8s} {r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]  p={r[3]:.4g} Holm(6)={p:.4g}")
ok = all(adj[i] < ALPHA and rows[i][1] > 0 for i, (a, b) in enumerate(con) if a == best)
print("  H22:", "SUPPORTED" if ok else "NOT SUPPORTED")
table("H23: cross-mode (train level/treadmill -> test ramp/stair), canon_wp1:last", [("canon_wp1:last", b) for b in ("w0:last", "pca_win", "mlp_ae", "gru_ae")], "cross_r2")

print("\nDescriptive: last-step vs window-mean readout, all-modes R2 (diff last-mean)")
for n in ("canon_wp1", "w0", "canon"):
    r = paired(get(n + ":last", "all_r2"), get(n + ":mean", "all_r2"))
    c = paired(get(n + ":last", "cross_r2"), get(n + ":mean", "cross_r2"))
    print(f"  {n:10s} all {r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]   cross {c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}]")
print("\nDescriptive: per-mode all-probe R2 (mean over splits)")
for n in ("canon_wp1:last", "w0:last", "pca_win", "gru_ae", "raw_window"):
    print(f"  {n:16s}", {m: round(float(np.nanmean([d[s]['emb'][n].get(f'mode_{m}_r2', np.nan) for s in seeds])), 3) for m in ("treadmill", "levelground", "ramp", "stair")})
if "rf_all_r2" in d[seeds[0]]["emb"]["w0:last"]:
    print("\nDescriptive RF probe all-modes R2:", {n: round(float(get(n, "rf_all_r2").mean()), 3) for n in ("canon_wp1:last", "w0:last", "pca_win", "gru_ae")})
