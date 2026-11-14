"""R4 supplementary (descriptive, PREREGISTRATION_17 R4): window-level PCA at the embedding widths of the other encoders, to show whether the compression budget explains the PCA-window vs RTRBM contrast.
Cohort 1 (66 channels, T=30 -> 1980 values per window): 64 (paper), 66 (= frame-wise width), 264 (= Stats width). Cohort 2 (18 channels -> 540 values): 64 (paper), 18 (= frame-wise width), 72 (= Stats width).
Windows, scaler, probes exactly as in rv_gait_cache.py / rv_shuffle_gait.py. PCA(n_components=D, random_state=0) fit on the training windows of the split, flattened (as baselines_lib.PCAWin).
Cache: cache/{c}/pcawin{D}_s{seed}.npz (same format as the other gait caches). usage: rv_pca_budget.py COHORT [BUDGET_S]"""
import os, sys, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, f"{REPO}/experiments"); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from imu_data_utils import split_imu_subjects
import rv_gait_cache as GC
cohort = sys.argv[1]; budget = float(sys.argv[2]) if len(sys.argv) > 2 else 150; T = 30; t0 = time.time()
DATASET = {"c1": "imu_full", "c2": "bailey2021_npy"}[cohort]; DDIR = f"data/{DATASET}"; DIMS = {"c1": [66, 264], "c2": [18, 72]}[cohort]
meta = json.load(open(f"{DDIR}/metadata.json"))["sessions"]; NV = int(meta[next(iter(meta))]["n_channels"])
for seed in GC.SEEDS_BY[cohort]:
    todo = [D for D in DIMS if not os.path.exists(f"{GC.CACHE}/{cohort}/pcawin{D}_s{seed}.npz")]
    if not todo: continue
    if time.time() - t0 > budget: print("TIME_BUDGET_REACHED"); break
    sp = split_imu_subjects(DDIR, seed=seed); sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in sp["train_files"]]
    def build(files):
        ws = []
        for f in files:
            d = sc.transform(np.load(f).astype(np.float32)); n = d.shape[0] // T; ws.append(d[: n * T].reshape(n, T, NV))
        return np.concatenate(ws).astype(np.float32)
    trw, tew = build(sp["train_files"]), build(sp["test_files"]); L = GC.labels(cohort, seed)
    assert len(trw) == len(L["tr_speed"]) and len(tew) == len(L["te_speed"])
    ftr, fte = trw.reshape(len(trw), -1), tew.reshape(len(tew), -1)
    for D in todo:
        p = PCA(D, random_state=0).fit(ftr); etr, ete = p.transform(ftr), p.transform(fte); lin, rf = GC.probe_correct(etr, ete, L)
        np.savez_compressed(f"{GC.CACHE}/{cohort}/pcawin{D}_s{seed}.npz", correct_lin=lin, correct_rf=rf, te_subj=L["te_subj"], te_speed=L["te_speed"], dim=D, var_explained=float(p.explained_variance_ratio_.sum()))
        print(cohort, seed, D, f"lin {lin.mean():.4f} rf {rf.mean():.4f} var {p.explained_variance_ratio_.sum():.3f}", int(time.time() - t0), "s", flush=True)
print("done", int(time.time() - t0), "s")
