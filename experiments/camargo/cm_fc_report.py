import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_analyze as A
HOR = [0, 5, 10, 20, 40]
ALPHA = 0.0125
R = [json.load(open(f"fc/s{s}.json")) for s in range(1, 11)]
print("splits", len(R))
out = {}
for k, lab in (("new", "PRIMARY: 13 new subjects"), ("orig", "secondary: original test subjects")):
    print("\n==", lab, "==  windows (split 1): train", R[0][k]["n_train"], "test", R[0][k]["n_test"])
    M = lambda m: np.array([r[k]["r2"][m] for r in R])  # splits x horizons
    print("  horizon (frames):", HOR)
    print("  oracle (true current phase -> future):", np.round(np.mean([r[k]["oracle"] for r in R], 0), 3))
    for m in ("canon_wp1", "w0", "canon", "pca_win", "mlp_ae", "gru_ae"):
        print(f"  R2 {m:10s}", np.round(M(m).mean(0), 3))
    g = M("canon_wp1") - M("w0")
    print("  gain canon_wp1 - w0 by horizon:", np.round(g.mean(0), 4))
    print("  per-horizon gain CI:", [f"[{A.contrast(g[:, i], np.zeros(10))[1]:+.3f},{A.contrast(g[:, i], np.zeros(10))[2]:+.3f}]" for i in range(5)])
    hi = HOR.index(20)
    F1 = A.contrast(g[:, hi], g[:, 0]); F2 = A.contrast(g[:, hi], np.zeros(10))
    F3 = A.contrast(M("canon_wp1")[:, hi], M("pca_win")[:, hi]); F4 = A.contrast(M("canon_wp1")[:, hi], M("gru_ae")[:, hi])
    rho = [stats.spearmanr(HOR, gi)[0] for gi in g]
    for n, c in (("F1 gain(20)-gain(0)", F1), ("F2 gain(20)>0", F2), ("F3 canon_wp1-pca_win @20", F3), ("F4 canon_wp1-gru_ae @20", F4)):
        print(f"  {n:28s} d={c[0]:+.4f} [{c[1]:+.4f},{c[2]:+.4f}] p={c[3]:.4g}  {'PASS' if (c[3] < ALPHA and c[1] > 0) else '----'}")
    print(f"  Spearman(gain, horizon) mean over splits {np.mean(rho):+.3f}")
    for m in ("pca_win", "gru_ae", "mlp_ae"):
        d = M("canon_wp1") - M(m)
        print(f"  canon_wp1 - {m} by horizon:", np.round(d.mean(0), 3))
    if k == "new":
        out = {n: bool(c[3] < ALPHA and c[1] > 0) for n, c in (("F1", F1), ("F2", F2), ("F3", F3), ("F4", F4))}
json.dump(out, open("fc_verdicts.json", "w"))
print("\nVERDICTS (new subjects):", out)
