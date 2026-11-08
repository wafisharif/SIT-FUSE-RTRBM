import json, sys
import numpy as np
sys.path.insert(0, ".")
import cm_analyze as A
d = json.load(open("rep_sn.json")); S = [str(s) for s in range(1, 11)]
g = lambda k, q: np.array([d[s][k][q] for s in S])
LB = ["pca_frame", "pca_win", "mlp_ae", "gru_ae"]
ALPHA = 0.025
e45 = json.load(open("e45.json"))
o = lambda k, q: np.array([e45[s][k][q] for s in S])
print("Mean mode balanced accuracy on AB15-AB30 (10 splits):  raw | per-subject-standardised   (orig raw | sn)")
for m in ["canon", "statfeat"] + LB:
    print(f"  {m:10s} RF {g('raw_'+m,'rf').mean():.3f} | {g('sn_'+m,'rf').mean():.3f}   lin {g('raw_'+m,'lin').mean():.3f} | {g('sn_'+m,'lin').mean():.3f}     (orig RF {o('raw_'+m,'rf').mean():.3f} | {o('sn_'+m,'rf').mean():.3f})")
print("\nH12': canon-sn vs learned baselines-sn, RF, Holm over 4 (alpha .025)")
pairs = [(g("sn_canon", "rf"), g("sn_" + b, "rf")) for b in LB]
rows = [A.contrast(a, b) for a, b in pairs]; adj = A.holm([r[3] for r in rows])
ok = True
for b, r, a in zip(LB, rows, adj):
    p = a < ALPHA and r[1] > 0; ok &= p
    od = (o("sn_canon", "rf") - o("sn_" + b, "rf")).mean()
    print(f"  canon-sn vs {b:10s} d={r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}] p={r[3]:.4g} Holm={a:.4g}  {'pass' if p else '----'}   (orig d={od:+.3f})")
gain = A.contrast(g("sn_canon", "rf"), g("raw_canon", "rf"))
print(f"  canon gain from standardisation (RF): {gain[0]:+.3f} [{gain[1]:+.3f},{gain[2]:+.3f}] p={gain[3]:.4g}   (orig +0.028)")
print("  H12':", "SUPPORTED" if ok else "NOT SUPPORTED")
print("  (descriptive) canon-sn vs statfeat-sn:", "d=%+.3f" % (g("sn_canon", "rf") - g("sn_statfeat", "rf")).mean())
print("\nH11': concat(canon+statfeat) vs statfeat and vs canon, linear probe, Holm over 2 (alpha .025)")
pairs = [(g("concat", "lin"), g("raw_statfeat", "lin")), (g("concat", "lin"), g("raw_canon", "lin"))]
rows = [A.contrast(a, b) for a, b in pairs]; adj = A.holm([r[3] for r in rows]); ok = True
for n, r, a in zip(("statfeat", "canon"), rows, adj):
    p = a < ALPHA and r[1] > 0; ok &= p
    print(f"  concat vs {n:9s} d={r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}] p={r[3]:.4g} Holm={a:.4g}  {'pass' if p else '----'}")
print("  H11':", "SUPPORTED" if ok else "NOT SUPPORTED")
print(f"  concat linear {g('concat','lin').mean():.3f}  rf {g('concat','rf').mean():.3f} | statfeat linear {g('raw_statfeat','lin').mean():.3f} rf {g('raw_statfeat','rf').mean():.3f} | canon linear {g('raw_canon','lin').mean():.3f} rf {g('raw_canon','rf').mean():.3f}   (reported)")
for n, k in (("statfeat", "raw_statfeat"), ("canon", "raw_canon")):
    r = A.contrast(g("concat", "rf"), g(k, "rf")); print(f"  (reported) concat vs {n} RF: d={r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]")
