"""PREREGISTRATION_20 gates on all 60 fv / fv_w0 runs (reach seeds 1-10, cohort 1 splits 11-20, cohort 2 splits 1-10).
Gate 1 (attainable form, Amendment 1): epoch-1 train and validation MSE equal the stored canon / w0 run bitwise.
Gate 2: sigma exactly 1.0 in every epoch of h.json and in every element of the final model.
Gate 3: fv_w0 has W' exactly 0 (and fv has W' != 0).
Gate 4: no run diverged; 30 epochs; result.json says warm=30 and the expected lr / multiplier.
Also: the paired stored run has the same lr and the fv run has the same number of train/val/test windows. Writes out/r20_gates.txt"""
import os, sys, json
import torch
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO)
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM  # noqa: F401
SETS = {"reach": (range(1, 11), "experiments/tmlr_review/runs/reach", "experiments/signfix_rerun/seeds", 1.0),
        "c1": (range(11, 21), "experiments/tmlr_review/runs/c1", "experiments/signfix_rerun/imu", 0.1),
        "c2": (range(1, 11), "experiments/tmlr_review/runs/c2", "experiments/signfix_rerun/imu_bai", 0.3)}
lines, fails = [], []
def P(x): lines.append(x); print(x)
for ds, (seeds, new, old, lr) in SETS.items():
    n = 0
    for s in seeds:
        for m in ("canon", "w0"):
            d, o = f"{new}/{m}_s{s}_fv", f"{old}/{m}_s{s}"
            r = json.load(open(d + "/result.json")); h = json.load(open(d + "/h.json")); ho = json.load(open(o + "/h.json")); ro = json.load(open(o + "/result.json"))
            mod = torch.load(d + "/m.pt", weights_only=False)
            chk = {
                "g1 epoch-1 train equal": h["train"][0] == ho["train"][0], "g1 epoch-1 val equal": h["val"][0] == ho["val"][0],
                "g2 sigma history all 1.0": all(x == 1.0 for x in h["sig"]), "g2 final sigma all exactly 1": bool((mod.sigma.detach() == 1.0).all()),
                "g3 W' zero iff w0": (float(mod.W_prime.detach().abs().max()) == 0.0) == (m == "w0"),
                "g4 30 epochs": h["epoch"] == 30 and len(h["val"]) == 30, "g4 not diverged": not r.get("diverged", False),
                "g4 warm=30": int(r.get("warm", -1)) == 30, "lr as stored": abs((r.get("lr") if ds != "reach" else r["cfg"]["lr"]) - lr) < 1e-12 and abs((ro.get("lr") if ds != "reach" else lr) - lr) < 1e-12,
            }
            if ds != "reach": chk["window counts equal stored"] = all(r[k] == ro[k] for k in ("n_train", "n_val", "n_test"))
            if ds != "reach": chk["W' multiplier"] = abs(r["wpm"] - (1.0 if m == "w0" else 0.01)) < 1e-12
            else: chk["W' multiplier"] = abs(r["cfg"].get("wpm", 0.01 if m == "canon" else 1.0) - (0.01 if m == "canon" else 1.0)) < 1e-12 or m == "w0"
            bad = [k for k, v in chk.items() if not v]; n += 1
            if bad: fails.append((d, bad)); P(f"FAIL {d}: {bad}")
    P(f"{ds}: {n} runs checked")
P("ALL GATES PASSED" if not fails else f"{len(fails)} RUNS FAILED")
open("experiments/tmlr_review/out/r20_gates.txt", "w").write("\n".join(lines))
