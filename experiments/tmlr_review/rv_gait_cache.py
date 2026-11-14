"""Per-window correctness of the two gait probes for every stored embedding directory (cohorts 1 and 2).
Probes are copied from experiments/signfix_rerun/analyze_cohort2.py::metrics (linear: LogisticRegression C=1; RF: 40 trees, random_state 0, every 4th training window).
Gate: the split-level accuracies recomputed here must equal the stored prereg_metrics.json (lin, rf) when that file exists.
Cache: experiments/tmlr_review/cache/{c1|c2}/{key}.npz with correct_lin, correct_rf, te_subj, te_speed.
usage: rv_gait_cache.py COHORT MANIFEST_NAME [BUDGET_S]   (manifest = function name in this file returning [(key, dir)])"""
import os, sys, json, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO)
OLD = {"c1": "experiments/signfix_rerun/imu", "c2": "experiments/signfix_rerun/imu_bai"}
NEW = {"c1": "experiments/tmlr_review/runs/c1", "c2": "experiments/tmlr_review/runs/c2"}
CACHE = "experiments/tmlr_review/cache"
SEEDS_BY = {"c1": list(range(11, 21)), "c2": list(range(1, 11))}  # splits reported in the paper: cohort 1 = pre-registered replication splits 11-20; cohort 2 = splits 1-10
SEEDS_C1_EXPLORATION = list(range(1, 11))
PAPER_LR = {"c1": 0.1, "c2": 0.3}  # lr of the paper's RTRBM runs (cohort 1 / cohort 2)


def labels(cohort, seed):
    L = np.load(f"{OLD[cohort]}/labels_s{seed}.npz")
    p = f"{NEW[cohort]}/labels_s{seed}.npz"
    if os.path.exists(p):  # independent rebuild by the new training script: must be identical
        N = np.load(p)
        for k in L.files: assert np.array_equal(L[k], N[k]), (cohort, seed, k)
    return L


def probe_correct(etr, ete, L):
    mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd
    ytr, yte = (L["tr_speed"] * 4).round().astype(int), (L["te_speed"] * 4).round().astype(int)
    lin = LogisticRegression(max_iter=3000, C=1.0).fit(Z(etr), ytr).predict(Z(ete)) == yte
    rf = RandomForestClassifier(40, random_state=0, n_jobs=2).fit(Z(etr[::4]), ytr[::4]).predict(Z(ete)) == yte
    return lin, rf


def run_one(cohort, key, d, seed, stored=None):
    out = f"{CACHE}/{cohort}/{key}.npz"
    if os.path.exists(out): return "cached"
    L = labels(cohort, seed); etr = np.load(f"{d}/etr.npy").astype(np.float64 if False else np.float32); ete = np.load(f"{d}/ete.npy").astype(np.float32)
    assert len(etr) == len(L["tr_speed"]) and len(ete) == len(L["te_speed"]), (d, len(etr), len(L["tr_speed"]))
    lin, rf = probe_correct(etr, ete, L)
    dev = (np.nan, np.nan)
    if stored and os.path.exists(stored):  # gate against the stored metrics (stored values came from another sklearn/BLAS build: tolerate |diff| <= 0.003 in accuracy)
        m = json.load(open(stored)); n = len(lin); dev = (round((lin.mean() - m["lin"]) * n, 3), round((rf.mean() - m["rf"]) * n, 3))
        assert abs(dev[0]) <= 0.003 * n and abs(dev[1]) <= 0.003 * n, (d, lin.mean(), m["lin"], rf.mean(), m["rf"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, correct_lin=lin, correct_rf=rf, te_subj=L["te_subj"], te_speed=L["te_speed"], dim=etr.shape[1], dev_windows=np.array(dev))
    return f"{lin.mean():.4f}/{rf.mean():.4f} dev_windows(lin,rf)={dev}"


def table4(cohort):
    """Models of Table 4 (seeds 1-10) + the 0.01x multiplier model."""
    SEEDS = SEEDS_BY[cohort] if not os.environ.get("C1_EXPLORATION") else SEEDS_C1_EXPLORATION
    names = {"canon_wp1": "canon_wp1", "w0": "w0", "pca_frame": "pca_frame", "pca_win": "pca_win", "mlp_ae": "mlp_ae", "gru_ae": "gru_ae", "stats": "statfeat", "canon": "canon"}
    J = []
    for s in SEEDS:
        for k, dn in names.items():
            d = f"{OLD[cohort]}/{dn}_s{s}"; J.append((f"{k}_s{s}", d, s, f"{d}/prereg_metrics.json"))
    return J


def bai_lowlr(cohort):
    """Cohort 2 existing lr neighbours of the headline contrast (study G): lr 0.1 and 0.03 for canon_wp1 and w0."""
    J = []
    for s in SEEDS_BY[cohort]:
        for m in ("canon_wp1", "w0"):
            for lr in ("0.1", "0.03"):
                d = f"{OLD[cohort]}/{m}_s{s}_lr{lr}"; J.append((f"{m}@lr{lr}_s{s}", d, s, None))
    return J


def new_runs(cohort):
    """Everything produced by experiments/tmlr_review/rv_gait_train.py for the reported splits (multiplier 0.1, lr neighbours, AE lr 3e-3)."""
    J = []
    for dn in sorted(os.listdir(NEW[cohort])) if os.path.isdir(NEW[cohort]) else []:
        if not os.path.exists(f"{NEW[cohort]}/{dn}/result.json") or not os.path.exists(f"{NEW[cohort]}/{dn}/ete.npy"): continue
        if "_s" not in dn: continue
        s = int(dn.split("_s")[1].split("_")[0])
        if s in SEEDS_BY[cohort]: J.append((dn, f"{NEW[cohort]}/{dn}", s, None))
    return J


if __name__ == "__main__":
    cohort, manifest = sys.argv[1], sys.argv[2]; budget = float(sys.argv[3]) if len(sys.argv) > 3 else 150; t0 = time.time()
    J = globals()[manifest](cohort); n_new = 0
    for key, d, s, stored in J:
        if time.time() - t0 > budget: print("TIME_BUDGET_REACHED"); break
        if not os.path.exists(f"{d}/ete.npy"): print("MISSING", d); continue
        r = run_one(cohort, key, d, s, stored)
        if r != "cached": n_new += 1; print(key, r, flush=True)
    print("done", len(J), "manifest entries;", n_new, "computed;", int(time.time() - t0), "s")
