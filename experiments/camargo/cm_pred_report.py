"""Batch 9 report (PREREGISTRATION_9): H25-H28, alpha .0125, paired over splits."""
import glob, json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_analyze as A

ALPHA = 0.0125
R = [json.load(open(f"pred_eval/s{s}.json")) for s in range(1, 11)]
print("splits:", len(R), "| lambda =", json.load(open("lam_choice.json"))["lam"])


def last(k, m):
    return np.array([r[k]["r2"][m][-1] for r in R])


def show(name, d, extra=""):
    print(f"  {name}: d={d[0]:+.4f} [{d[1]:+.4f},{d[2]:+.4f}] p={d[3]:.4g} {extra}")


out = {}
for k, lab in (("new", "PRIMARY: 13 new subjects"), ("orig", "secondary: original test subjects")):
    print("\n==", lab, "==")
    for m in ("wp1_pred", "w0_pred", "canon_wp1", "w0"):
        print(f"  phase R2 (t=29) {m:10s} {last(k, m).mean():.4f}")
    pw = np.array([r[k]["pca_win_r2"] for r in R])
    print(f"  phase R2 pca_win    {pw.mean():.4f}")
    h25 = A.contrast(last(k, "wp1_pred"), last(k, "canon_wp1"))
    h26 = A.contrast(last(k, "wp1_pred"), pw)
    dd_new = last(k, "wp1_pred") - last(k, "w0_pred")
    dd_old = last(k, "canon_wp1") - last(k, "w0")
    h27 = A.contrast(dd_new, dd_old)
    show("H25 wp1_pred - canon_wp1", h25)
    show("H26 wp1_pred - pca_win  ", h26)
    show("H27 (wp1_pred-w0_pred) - (canon_wp1-w0)", h27, f"[recurrence effect: new {dd_new.mean():+.4f}, old {dd_old.mean():+.4f}]")
    mk = k + "_mode"
    for pr in ("rf", "lin"):
        a = np.array([r[mk]["wp1_pred"][pr] for r in R]); b = np.array([r[mk]["canon_wp1"][pr] for r in R])
        h28 = A.contrast(a, b)
        print(f"  mode acc {pr}: wp1_pred {a.mean():.4f} canon_wp1 {b.mean():.4f} w0_pred {np.mean([r[mk]['w0_pred'][pr] for r in R]):.4f}")
        show(f"  H28 {pr} wp1_pred - canon_wp1", h28, "<-- pre-registered probe" if pr == "rf" else "(reported)")
        if k == "new" and pr == "rf":
            out["H28"] = bool(h28[1] > -0.02)
    if k == "new":
        ps = [h25[3], h26[3], h27[3]]
        out["H25"] = bool(h25[3] < ALPHA and h25[1] > 0)
        out["H26"] = bool(h26[3] < ALPHA and h26[1] > 0)
        out["H27"] = bool(h27[3] < ALPHA and h27[1] > 0)
    print("  one-step prediction error pe:", {m: round(float(np.mean([r[mk][m + '_pe'] for r in R])), 2) for m in ("wp1_pred", "w0_pred", "canon_wp1", "canon")})
    print("  recon error re:              ", {m: round(float(np.mean([r[mk][m + '_re'] for r in R])), 2) for m in ("wp1_pred", "w0_pred", "canon_wp1", "canon")})
    print("  H24-style curve t=2..29 (phase R2):")
    for m in ("wp1_pred", "w0_pred", "canon_wp1", "w0"):
        print(f"    {m:10s}", np.round(np.mean([r[k]["r2"][m] for r in R], 0), 3))
    for a, b in (("wp1_pred", "w0_pred"), ("canon_wp1", "w0")):
        g = np.array([np.array(r[k]["r2"][a]) - np.array(r[k]["r2"][b]) for r in R])
        print(f"    gain {a}-{b}:", np.round(g.mean(0), 3))
print("\n=== VERDICTS (new subjects; H28 = non-inferiority) ===")
for k, v in out.items():
    print(f"  {k}: {'SUPPORTED' if v else 'not supported'}")
json.dump(out, open("pred_verdicts.json", "w"))
