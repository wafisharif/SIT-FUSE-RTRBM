import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_analyze as A
ALPHA = 0.0125
C = ["P", "V1", "V3", "V7", "V14"]
NCH = [0, 1, 3, 7, 14]
R = {c: [json.load(open(f"vel_eval/{c}_s{s}.json")) for s in range(1, 11)] for c in C}
out = {}
for k, lab in (("new", "PRIMARY: 13 new subjects"), ("orig", "secondary: original test subjects")):
    print("\n==", lab, "==")
    r2 = lambda c, m: np.array([r[k]["r2"][m][-1] for r in R[c]])
    g = {c: r2(c, "canon_wp1") - r2(c, "w0") for c in C}
    print("  channels:", NCH)
    for c in C:
        ci = A.contrast(g[c], np.zeros(10))
        print(f"  {c:4s} canon_wp1 {r2(c,'canon_wp1').mean():.4f} w0 {r2(c,'w0').mean():.4f} gain {g[c].mean():+.4f} [{ci[1]:+.4f},{ci[2]:+.4f}]")
    for n, a, b in (("E1 g(P)-g(V1)", "P", "V1"), ("E2 g(V1)-g(V3)", "V1", "V3"), ("E3 g(V3)-g(V7)", "V3", "V7")):
        c = A.contrast(g[a], g[b])
        print(f"  {n:16s} d={c[0]:+.4f} [{c[1]:+.4f},{c[2]:+.4f}] p={c[3]:.4g} {'PASS' if (c[3] < ALPHA and c[1] > 0) else '----'}")
        if k == "new":
            out[n.split()[0]] = bool(c[3] < ALPHA and c[1] > 0)
    doses = NCH[:4]
    rho = np.array([stats.spearmanr(doses, [g[c][i] for c in C[:4]])[0] for i in range(10)])
    rng = np.random.RandomState(0)
    bs = np.percentile([rho[rng.randint(0, 10, 10)].mean() for _ in range(5000)], [2.5, 97.5])
    print(f"  E4 Spearman(doses 0,1,3,7 ; gain) mean {rho.mean():+.3f} bootstrap CI [{bs[0]:+.3f},{bs[1]:+.3f}]")
    if k == "new":
        out["E4"] = bool(bs[1] < 0)
    print("  w0 R2 by dose:", {c: round(float(r2(c, 'w0').mean()), 4) for c in C})
    print("  canon_wp1 R2 by dose:", {c: round(float(r2(c, 'canon_wp1').mean()), 4) for c in C})
    print("  mode acc RF (canon_wp1 | w0):", {c: (round(float(np.mean([r['new_mode']['canon_wp1']['rf'] for r in R[c]])), 3), round(float(np.mean([r['new_mode']['w0']['rf'] for r in R[c]])), 3)) for c in C} if k == "new" else "")
json.dump(out, open("vel2_verdicts.json", "w"))
print("\nVERDICTS:", out)
