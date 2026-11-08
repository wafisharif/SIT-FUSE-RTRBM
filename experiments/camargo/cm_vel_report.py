import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_analyze as A
ALPHA = 0.0125
C = ["P", "V7", "V14", "V14s"]
R = {c: [json.load(open(f"vel_eval/{c}_s{s}.json")) for s in range(1, 11)] for c in C}
TS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29]
out = {}
for k, lab in (("new", "PRIMARY: 13 new subjects"), ("orig", "secondary: original test subjects")):
    print("\n==", lab, "==")
    r2 = lambda c, m: np.array([r[k]["r2"][m][-1] for r in R[c]])
    g = {c: r2(c, "canon_wp1") - r2(c, "w0") for c in C}
    for c in C:
        ci = A.contrast(g[c], np.zeros(10))
        print(f"  {c:5s} phase R2 (t=29): canon_wp1 {r2(c,'canon_wp1').mean():.4f}  w0 {r2(c,'w0').mean():.4f}  gain {g[c].mean():+.4f} [{ci[1]:+.4f},{ci[2]:+.4f}]")
    D = {"D1 g(P)-g(V14)": (g["P"], g["V14"]), "D2 g(P)-g(V7)": (g["P"], g["V7"]), "D3 g(V7)-g(V14)": (g["V7"], g["V14"]), "D4 g(V14s)-g(V14)": (g["V14s"], g["V14"])}
    for n, (a, b) in D.items():
        c = A.contrast(a, b)
        print(f"  {n:20s} d={c[0]:+.4f} [{c[1]:+.4f},{c[2]:+.4f}] p={c[3]:.4g} {'PASS' if (c[3] < ALPHA and c[1] > 0) else '----'}")
        if k == "new":
            out[n.split()[0]] = bool(c[3] < ALPHA and c[1] > 0)
    print("  w0 phase R2 by condition (mechanism check):", {c: round(float(r2(c, 'w0').mean()), 4) for c in C})
    print("  canon_wp1 phase R2 by condition:           ", {c: round(float(r2(c, 'canon_wp1').mean()), 4) for c in C})
    print("  gain curve by time step, V14:", np.round(np.mean([np.array(r[k]["r2"]["canon_wp1"]) - np.array(r[k]["r2"]["w0"]) for r in R["V14"]], 0), 3))
    print("  gain curve by time step, P:  ", np.round(np.mean([np.array(r[k]["r2"]["canon_wp1"]) - np.array(r[k]["r2"]["w0"]) for r in R["P"]], 0), 3))
    # w0 improvement test
    for c in ("V7", "V14"):
        d = A.contrast(r2(c, "w0"), r2("P", "w0")); print(f"  w0 R2 {c} - P: d={d[0]:+.4f} [{d[1]:+.4f},{d[2]:+.4f}]")
d1 = A.contrast(np.array([r["new"]["r2"]["w0"][-1] for r in R["V14s"]]), np.array([r["new"]["r2"]["w0"][-1] for r in R["P"]]))
print(f"  (control) w0 R2 V14s - P: d={d1[0]:+.4f} [{d1[1]:+.4f},{d1[2]:+.4f}]")
print("\nmode accuracy (RF / lin), new subjects:")
for c in C:
    print(f"  {c:5s}", {m: (round(float(np.mean([r['new_mode'][m]['rf'] for r in R[c]])), 3), round(float(np.mean([r['new_mode'][m]['lin'] for r in R[c]])), 3)) for m in ("canon_wp1", "w0")})
print("training: final val MSE / sigma (canon_wp1, w0)")
for c in C[1:]:
    print(f"  {c:5s}", {m: (round(float(np.mean([r['train'][m]['val_mse_final'] for r in R[c]])), 1), round(float(np.mean([r['train'][m]['sigma_mean'] for r in R[c]])), 3)) for m in ("canon_wp1", "w0")})
json.dump(out, open("vel_verdicts.json", "w"))
# interpretation rule
inter = out["D1"] and out["D3"] and out["D4"]
print("\nVERDICTS:", out, "| 'velocity substitutes for recurrence' (D1&D3&D4 and w0 rises):", inter)
