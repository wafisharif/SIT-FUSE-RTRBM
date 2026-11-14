import os
"""Canonical RTDBN pipeline (T=20, n_h=64, k=10) -- re-creation of the (lost) dev_repo_pipeline.py
that produced experiments/dev_repo_100/{summary.json,trainval_embeddings.npy,test_embeddings.npy,
encoder_final_state.pt}, with a switch for the energy sign so the harness can be VALIDATED against
the old numbers (ENERGY_MODE=buggy reproduces the pre-fix, wrong-sign energy) before the corrected
run (ENERGY_MODE=fixed, the default, uses the repaired repo code).

Usage: ENERGY_MODE={fixed|buggy} OUT=<dir name under experiments/signfix_rerun> python canonical_pipeline.py
Resumable: checkpoints every epoch; re-invoke until it prints ALL_STAGES_COMPLETE.
"""
import glob, json, os, sys, time, logging
logging.disable(logging.CRITICAL)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import entropy as scipy_entropy
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
sys.path.insert(0, REPO)
os.chdir(REPO)

from sit_fuse_rtrbm.temporal.rtdbn import RTDBN
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as _RTV
_RTV.negative_particle = os.environ.get("NEGP", "mean")
_SUF = os.environ.get("OUTSUF", "")
from sit_fuse_rtrbm.temporal import rt_variance_gaussian_rbm as _rvg
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset

ENERGY_MODE = os.environ.get("ENERGY_MODE", "fixed")
assert ENERGY_MODE in ("fixed", "buggy")
if ENERGY_MODE == "buggy":
    def _buggy_energy(self, samples, h_prev):
        sigma_sq = torch.pow(self.sigma, 2) + _rvg.c.EPSILON
        v_scaled = torch.div(samples, sigma_sq)
        recurrent_bias = F.linear(h_prev, self.W_prime, self.b)
        activations = F.linear(v_scaled, self.W.t()) + recurrent_bias
        h = torch.sum(nn.Softplus()(activations), dim=1)
        v = torch.sum(torch.div(torch.pow(samples - self.a, 2), 2 * sigma_sq), dim=1)
        return -v - h
    _rvg.RTVarianceGaussianRBM.energy = _buggy_energy

DATA_DIR = "data/reach_fixed_biased_100"
OUT_DIR = os.path.join("experiments", "signfix_rerun", os.environ.get("OUT", "dev_repo_100") + _SUF)
N_VISIBLE, N_HIDDEN, SEQ_LEN, N_CLUSTERS = 80, 64, 20, 10
BATCH_SIZE, WARMUP_EPOCHS, FULL_EPOCHS = 32, 15, 15
TOTAL_EPOCHS = WARMUP_EPOCHS + FULL_EPOCHS
ENCODER_LR, SEED, TIME_BUDGET_S = 0.001, int(os.environ.get("SEED", "42")), int(os.environ.get("TIME_BUDGET_S", "140"))
os.makedirs(OUT_DIR, exist_ok=True)
MODEL_PATH = os.path.join(OUT_DIR, "_model.pt")
HIST_PATH = os.path.join(OUT_DIR, "_history.json")
SUMMARY_PATH = os.path.join(OUT_DIR, "summary.json")

QPOS, QVEL, TIP_POS, REACH_ERR, ACT = slice(0, 20), slice(20, 40), slice(40, 43), slice(43, 46), slice(46, 80)
GROUPS = {"qpos": QPOS, "qvel": QVEL, "tip_pos": TIP_POS, "reach_err": REACH_ERR, "act": ACT}

if os.path.exists(SUMMARY_PATH):
    print("ALREADY_COMPLETE"); sys.exit(0)

all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
np.random.seed(SEED)
indices = np.random.permutation(len(all_files))
n_train, n_val = int(len(all_files) * 0.70), int(len(all_files) * 0.85)
train_files = [all_files[i] for i in indices[:n_train]]
val_files = [all_files[i] for i in indices[n_train:n_val]]
test_files = [all_files[i] for i in indices[n_val:]]
print(f"[{ENERGY_MODE}] train={len(train_files)} val={len(val_files)} test={len(test_files)}", flush=True)

scaler = StandardScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))


def _window_single_trial(data, seq_len):
    n = data.shape[0] - seq_len + 1
    out = np.zeros((n, seq_len, data.shape[1]), dtype=np.float32)
    for i in range(n):
        out[i] = data[i:i + seq_len]
    return out


def build_dataset(files, do_shuffle):
    seqs = np.concatenate([_window_single_trial(scaler.transform(np.load(f).astype(np.float32)), SEQ_LEN) for f in files], axis=0)
    if do_shuffle:
        seqs = seqs[np.random.permutation(len(seqs))]
    ds = SFTemporalDataset()
    ds.data_full, ds.targets_full, ds.seq_len, ds.transform = seqs, np.zeros(len(seqs)), SEQ_LEN, None
    return ds


train_ds = build_dataset(train_files, True)
START = time.time()
if os.path.exists(HIST_PATH):
    hist = json.load(open(HIST_PATH))
    model = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    print(f"[resume] epoch {hist['epoch']}/{TOTAL_EPOCHS}", flush=True)
else:
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = RTDBN(model=("variance_gaussian",), n_visible=N_VISIBLE, n_hidden=(N_HIDDEN,), steps=(1,),
                  learning_rate=(ENCODER_LR,), momentum=(0.0,), decay=(0.0,), temperature=(1.0,),
                  use_gpu=False, n_clusters=N_CLUSTERS)
    hist = {"epoch": 0, "mse": []}

for epoch in range(hist["epoch"], TOTAL_EPOCHS):
    model.models[0].sigma.requires_grad_(epoch >= WARMUP_EPOCHS)
    model.models[0].fit(train_ds, batch_size=BATCH_SIZE, epochs=1)
    hist["epoch"] = epoch + 1
    hist["mse"].append(float(model.models[0].history["mse"][-1]))
    torch.save(model, MODEL_PATH + ".tmp"); os.replace(MODEL_PATH + ".tmp", MODEL_PATH)
    json.dump(hist, open(HIST_PATH + ".tmp", "w")); os.replace(HIST_PATH + ".tmp", HIST_PATH)
    if time.time() - START > TIME_BUDGET_S and epoch + 1 < TOTAL_EPOCHS:
        print(f"  [checkpoint] epoch {epoch+1}/{TOTAL_EPOCHS} MSE {hist['mse'][-1]:.2f}", flush=True)
        sys.exit(0)
print(f"Training complete: first MSE {hist['mse'][0]:.4f} -> final MSE {hist['mse'][-1]:.4f}", flush=True)

trainval_ds = build_dataset(train_files + val_files, False)
test_ds = build_dataset(test_files, False)
trainval_emb, _ = model.get_cluster_assignments(trainval_ds, batch_size=BATCH_SIZE)
test_emb, _ = model.get_cluster_assignments(test_ds, batch_size=BATCH_SIZE)
tv, te = trainval_emb.numpy(), test_emb.numpy()
np.save(os.path.join(OUT_DIR, "trainval_embeddings.npy"), tv)
np.save(os.path.join(OUT_DIR, "test_embeddings.npy"), te)
torch.save(model.models[0].state_dict(), os.path.join(OUT_DIR, "encoder_final_state.pt"))

# k sweep (k=2..20): silhouette seeded/5000-sample, same convention as the primary pipeline
sweep = {"k": [], "silhouette": [], "inertia": [], "entropy": [], "clusters_used": []}
for k in range(2, 21):
    km_k = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    a = km_k.fit_predict(tv)
    u, cnt = np.unique(a, return_counts=True)
    sweep["k"].append(k)
    sweep["silhouette"].append(float(silhouette_score(tv, a, sample_size=min(5000, len(tv)), random_state=SEED)))
    sweep["inertia"].append(float(km_k.inertia_))
    sweep["entropy"].append(float(scipy_entropy(cnt / cnt.sum()) / np.log(k)))
    sweep["clusters_used"].append(int(len(u)))

km = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
assign = km.fit_predict(tv)
u, cnt = np.unique(assign, return_counts=True)
sil_tv = float(silhouette_score(tv, assign, sample_size=min(5000, len(tv)), random_state=SEED))
ent_tv = float(scipy_entropy(cnt / cnt.sum()) / np.log(N_CLUSTERS))
pca = PCA(n_components=2); pca.fit_transform(tv)
test_assign = km.predict(te)
ut, ct = np.unique(test_assign, return_counts=True)
sil_te = float(silhouette_score(te, test_assign, random_state=SEED)) if len(ut) > 1 else -1.0
ent_te = float(scipy_entropy(ct / ct.sum()) / np.log(N_CLUSTERS))
test_mse, recon = model.models[0].reconstruct(test_ds)
test_mse = float(test_mse)

data_t = torch.as_tensor(test_ds.data_full); recon = recon.detach().cpu()
mse_ch = ((data_t - recon) ** 2).mean(dim=(0, 1)).numpy()
var_ch = data_t.reshape(-1, N_VISIBLE).numpy().var(axis=0)
r2 = 1.0 - mse_ch / np.maximum(var_ch, 1e-8)
by_group = {n: {"mean_mse": float(mse_ch[s].mean()), "median_r2": float(np.median(r2[s])),
                "min_r2": float(r2[s].min()), "n_r2_negative": int((r2[s] < 0).sum())} for n, s in GROUPS.items()}

summary = {
    "energy_mode": ENERGY_MODE, "data_dir": DATA_DIR, "n_episodes": len(all_files),
    "n_train_val_sequences": int(len(tv)), "n_test_sequences": int(len(te)),
    "encoder_first_mse": hist["mse"][0], "encoder_final_mse": hist["mse"][-1],
    "pca_var_ratio": [float(x) for x in pca.explained_variance_ratio_],
    "k_sweep": sweep,
    "k10_trainval": {"silhouette": sil_tv, "normalized_entropy": ent_tv, "n_clusters_used": int(len(u)),
                     "min_cluster_size": int(cnt.min()), "max_cluster_size": int(cnt.max()),
                     "cluster_sizes": {str(int(i)): int(c) for i, c in zip(u, cnt)}},
    "k10_test": {"silhouette": sil_te, "normalized_entropy": ent_te, "n_clusters_used": int(len(ut)),
                 "min_cluster_size": int(ct.min()), "max_cluster_size": int(ct.max()),
                 "test_reconstruction_mse": test_mse, "silhouette_gap_vs_trainval": abs(sil_tv - sil_te)},
    "n_test_episodes": len(test_files),
    "per_channel": {"median_channel_r2": float(np.median(r2)), "n_channels_r2_negative": int((r2 < 0).sum()),
                    "per_element_mse_mean": float(mse_ch.mean()), "by_group": by_group},
    "pca_cumulative_2": float(sum(pca.explained_variance_ratio_)),
}
json.dump(summary, open(SUMMARY_PATH, "w"), indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "k_sweep"}, indent=1))
print("ALL_STAGES_COMPLETE")
