"""Raw summary-statistics baseline for the gait cohorts (reviewer-requested control).
Embedding of a window = per-channel [mean, std, min, max] over the T=30 frames (4*n_channels features, no training, no learned parameters).
Same subject-level splits (seeds 1-10), same StandardScaler (fit on training sessions), same non-overlapping T=30 windows as imu_run.py.
env: DATASET in imu_full|bailey2021_npy. Writes {imu|imu_bai}/statfeat_s{SEED}/{etr,ete}.npy and prereg_metrics.json (same probes as analyze_cohort2.py)."""
import os, sys, json
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
REPO = os.environ.get("REPO", "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"); os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments")
from imu_data_utils import split_imu_subjects
DATASET = os.environ.get("DATASET", "imu_full"); DDIR = f"data/{DATASET}"; IROOT = "experiments/signfix_rerun/" + ("imu" if DATASET == "imu_full" else "imu_bai"); T = 30
meta = json.load(open(f"{DDIR}/metadata.json"))["sessions"]; NV = int(meta[next(iter(meta))]["n_channels"])


def feats(w): return np.concatenate([w.mean(1), w.std(1), w.min(1), w.max(1)], axis=1).astype(np.float32)


def metrics(etr, ete, L):  # identical to analyze_cohort2.metrics
    mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd
    ytr, yte = (L["tr_speed"] * 4).round().astype(int), (L["te_speed"] * 4).round().astype(int)
    return None, ytr, yte, Z


def probe(etr, ete, L, s):
    _, ytr, yte, Z = metrics(etr, ete, L)
    acc = LogisticRegression(max_iter=3000, C=1.0).fit(Z(etr), ytr).score(Z(ete), yte); rng = np.random.default_rng(s); a3 = []
    for rep in range(5):
        idx = []
        for c in np.unique(ytr): subj = rng.choice(np.unique(L["tr_subj"][ytr == c]), 3, replace=False); idx += list(np.where(np.isin(L["tr_subj"], subj) & (ytr == c))[0])
        a3.append(LogisticRegression(max_iter=3000).fit(Z(etr[idx]), ytr[idx]).score(Z(ete), yte))
    rf = RandomForestClassifier(40, random_state=0, n_jobs=2).fit(Z(etr[::4]), ytr[::4]).score(Z(ete), yte)
    return {"lin": acc, "sub3": float(np.mean(a3)), "rf": rf}


for SEED in [int(x) for x in os.environ.get("SEEDS", ",".join(map(str, range(1, 11)))).split(",")]:
    OUT = f"{IROOT}/statfeat_s{SEED}"; os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f"{OUT}/prereg_metrics.json"): continue
    sp = split_imu_subjects(DDIR, seed=SEED); sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in sp["train_files"]]
    def build(files):
        ws = []
        for f in files:
            d = sc.transform(np.load(f).astype(np.float32)); n = d.shape[0] // T; ws.append(d[: n * T].reshape(n, T, NV))
        return np.concatenate(ws).astype(np.float32)
    etr, ete = feats(build(sp["train_files"])), feats(build(sp["test_files"]))
    L = np.load(f"{IROOT}/labels_s{SEED}.npz"); assert len(etr) == len(L["tr_speed"]) and len(ete) == len(L["te_speed"]), (len(etr), len(L["tr_speed"]))
    np.save(f"{OUT}/etr.npy", etr); np.save(f"{OUT}/ete.npy", ete)
    m = probe(etr, ete, L, SEED); json.dump(m, open(f"{OUT}/prereg_metrics.json", "w")); print(DATASET, SEED, m, flush=True)
