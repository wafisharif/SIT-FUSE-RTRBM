"""CRBM-style autoregressive-memory ablation: does conditioning on a fixed
window of past visible frames (instead of a recurrent hidden state) beat
the W'=0 baseline or the gated recurrence?

Trains RTCRBMVarianceGaussianRBM (n_v=80, n_h=64, order=5, T=20 seq_len,
30 epochs, 15-epoch sigma warmup, same seed/data/batch_size as the
canonical/W'=0/gated ablations), with the one architectural change:
memory comes from directly conditioning the hidden and visible biases on
the 5 preceding ground-truth visible frames (Taylor, Hinton & Roweis 2006
CRBM), not from any recurrent hidden state. Same evaluation suite as the
other three ablations for a direct four-way comparison.
"""
import glob
import json
import os
import sys
import time
import logging
logging.disable(logging.CRITICAL)

import numpy as np
import torch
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
MODE = os.environ.get("MODE", "pcd")
from sit_fuse_rtrbm.temporal.rt_crbm_full_variance_gaussian_rbm import RTCRBMFullVarianceGaussianRBM as _Full
from sit_fuse_rtrbm.temporal.rt_crbm_variance_gaussian_rbm import RTCRBMVarianceGaussianRBM as _CB
if MODE == "cd1":
    _Full.fit_subseries = _CB.fit_subseries
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset

DATA_DIR = "data/reach_fixed_biased_100"
OUT_DIR = "experiments/signfix_rerun/crbm_full_" + MODE + _SUF
N_VISIBLE = 80
N_HIDDEN = 64
SEQ_LEN = 20
ORDER = 5
N_CLUSTERS = 10
BATCH_SIZE = 32
WARMUP_EPOCHS = 15
FULL_EPOCHS = 15
TOTAL_EPOCHS = WARMUP_EPOCHS + FULL_EPOCHS
ENCODER_LR = 0.001
SEED = 42
TIME_BUDGET_S = int(os.environ.get("TIME_BUDGET_S", "100"))
os.makedirs(OUT_DIR, exist_ok=True)

QPOS = slice(0, 20)
QVEL = slice(20, 40)
TIP_POS = slice(40, 43)
REACH_ERR = slice(43, 46)
ACT = slice(46, 80)
GROUPS = {"qpos": QPOS, "qvel": QVEL, "tip_pos": TIP_POS, "reach_err": REACH_ERR, "act": ACT}

MODEL_PATH = os.path.join(OUT_DIR, "_model.pt")
HIST_PATH = os.path.join(OUT_DIR, "_history.json")
RESULT_PATH = os.path.join(OUT_DIR, "result.json")

if os.path.exists(RESULT_PATH):
    with open(RESULT_PATH) as f:
        print(json.dumps(json.load(f), indent=2))
    print("ALREADY_COMPLETE")
    sys.exit(0)

all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
print(f"Found {len(all_files)} episodes", flush=True)

np.random.seed(SEED)
indices = np.random.permutation(len(all_files))
n_train = int(len(all_files) * 0.70)
n_val = int(len(all_files) * 0.85)
train_files = [all_files[i] for i in indices[:n_train]]
val_files = [all_files[i] for i in indices[n_train:n_val]]
test_files = [all_files[i] for i in indices[n_val:]]
print(f"train={len(train_files)} val={len(val_files)} test={len(test_files)}", flush=True)

scaler = StandardScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))


def _window_single_trial(data, seq_len):
    n_timesteps, n_features = data.shape
    n_sequences = n_timesteps - seq_len + 1
    sequences = np.zeros((n_sequences, seq_len, n_features), dtype=np.float32)
    for i in range(n_sequences):
        sequences[i] = data[i:i + seq_len]
    return sequences


def build_dataset(files, do_shuffle):
    all_seq = []
    for fpath in files:
        ep = scaler.transform(np.load(fpath).astype(np.float32))
        all_seq.append(_window_single_trial(ep, SEQ_LEN))
    seqs = np.concatenate(all_seq, axis=0)
    if do_shuffle:
        order = np.random.permutation(len(seqs))
        seqs = seqs[order]
    ds = SFTemporalDataset()
    ds.data_full = seqs
    ds.targets_full = np.zeros(len(seqs))
    ds.seq_len = SEQ_LEN
    ds.transform = None
    return ds


train_ds = build_dataset(train_files, do_shuffle=True)
print(f"train windows: {len(train_ds)}", flush=True)

START = time.time()

if os.path.exists(HIST_PATH):
    with open(HIST_PATH) as f:
        hist = json.load(f)
    model = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    start_epoch = hist["epoch"]
    print(f"[resume] at epoch {start_epoch}/{TOTAL_EPOCHS}", flush=True)
else:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = RTDBN(
        model=("crbm_variance_gaussian",), n_visible=N_VISIBLE, n_hidden=(N_HIDDEN,),
        steps=(1,), learning_rate=(ENCODER_LR,), momentum=(0.0,), decay=(0.0,),
        temperature=(1.0,), use_gpu=False, n_clusters=N_CLUSTERS,
    )
    _m = _Full(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=ENCODER_LR, momentum=0.0, decay=0.0,
               temperature=1.0, use_gpu=False, order=ORDER)
    model.models[0] = _m
    hist = {"epoch": 0, "mse": [], "A_norm": []}
    start_epoch = 0
    print(f"[start] CRBM-style ablation: RTCRBMVarianceGaussianRBM, order={ORDER}.", flush=True)

for epoch in range(start_epoch, TOTAL_EPOCHS):
    model.models[0].sigma.requires_grad_(epoch >= WARMUP_EPOCHS)
    model.models[0].fit(train_ds, batch_size=BATCH_SIZE, epochs=1)
    hist["epoch"] = epoch + 1
    hist["mse"].append(float(model.models[0].history["mse"][-1]))
    hist["A_norm"].append(float(model.models[0].A.norm()))
    print(f"  epoch {epoch+1} mse {hist['mse'][-1]:.1f} |A|={hist['A_norm'][-1]:.3f} sigma_mean={float(model.models[0].sigma.mean()):.3f}", flush=True)
    if (not np.isfinite(hist["mse"][-1])) or hist["mse"][-1] > 5000:
        print("DIVERGED", flush=True); torch.save(model, MODEL_PATH); json.dump(hist, open(HIST_PATH,"w")); sys.exit(0)
    torch.save(model, MODEL_PATH + '.tmp'); os.replace(MODEL_PATH + '.tmp', MODEL_PATH)
    with open(HIST_PATH, "w") as f:
        json.dump(hist, f)
    elapsed = time.time() - START
    if elapsed > TIME_BUDGET_S and epoch + 1 < TOTAL_EPOCHS:
        print(f"  [checkpoint] epoch {epoch+1}/{TOTAL_EPOCHS} (MSE {hist['mse'][-1]:.2f}), "
              f"stopping for time budget", flush=True)
        sys.exit(0)

print(f"Training complete: first MSE {hist['mse'][0]:.2f} -> final MSE {hist['mse'][-1]:.2f}", flush=True)

val_ds = build_dataset(val_files, do_shuffle=False)
trainval_ds = build_dataset(train_files + val_files, do_shuffle=False)
test_ds = build_dataset(test_files, do_shuffle=False)

trainval_emb, _ = model.get_cluster_assignments(trainval_ds, batch_size=BATCH_SIZE)
trainval_np = trainval_emb.numpy()
test_emb, _ = model.get_cluster_assignments(test_ds, batch_size=BATCH_SIZE)
test_np = test_emb.numpy()
print(f"trainval embeddings: {trainval_np.shape}  test embeddings: {test_np.shape}", flush=True)

km = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
trainval_assign = km.fit_predict(trainval_np)
unique, counts = np.unique(trainval_assign, return_counts=True)
probs = counts / counts.sum()
entropy_trainval = scipy_entropy(probs) / np.log(N_CLUSTERS)
sil_trainval = silhouette_score(trainval_np, trainval_assign,
                                 sample_size=min(5000, len(trainval_np)), random_state=SEED)

pca = PCA(n_components=2)
pca.fit_transform(trainval_np)
var_ratio = pca.explained_variance_ratio_

test_assign = km.predict(test_np)
unique_t, counts_t = np.unique(test_assign, return_counts=True)
probs_t = counts_t / counts_t.sum()
entropy_test = scipy_entropy(probs_t) / np.log(N_CLUSTERS)
sil_test = silhouette_score(test_np, test_assign, random_state=SEED) if len(unique_t) > 1 else -1.0

test_mse_agg, recon = model.models[0].reconstruct(test_ds)
test_mse_agg = float(test_mse_agg)

data_t = torch.as_tensor(test_ds.data_full)
recon = recon.detach().cpu()
err = (data_t - recon) ** 2
per_channel_mse = err.mean(dim=(0, 1)).numpy()
test_flat = data_t.reshape(-1, N_VISIBLE).numpy()
per_channel_var = test_flat.var(axis=0)
per_channel_r2 = 1.0 - per_channel_mse / np.maximum(per_channel_var, 1e-8)

by_group = {}
for name, sl in GROUPS.items():
    g_r2 = per_channel_r2[sl]
    by_group[name] = {
        "mean_mse": float(per_channel_mse[sl].mean()),
        "median_r2": float(np.median(g_r2)),
        "min_r2": float(g_r2.min()),
        "n_r2_negative": int((g_r2 < 0).sum()),
    }

result = {
    "config": f"CRBM-style autoregressive memory (RTCRBMVarianceGaussianRBM, order={ORDER})",
    "n_visible": N_VISIBLE, "n_hidden": N_HIDDEN, "seq_len": SEQ_LEN, "order": ORDER,
    "first_mse": float(hist["mse"][0]), "final_mse": float(hist["mse"][-1]),
    "n_trainval_sequences": len(trainval_np), "n_test_sequences": len(test_np),
    "trainval_silhouette": float(sil_trainval), "trainval_entropy": float(entropy_trainval),
    "trainval_n_clusters_used": int(len(unique)),
    "trainval_min_cluster_size": int(counts.min()), "trainval_max_cluster_size": int(counts.max()),
    "pca_var_ratio": [float(v) for v in var_ratio],
    "test_silhouette": float(sil_test), "test_entropy": float(entropy_test),
    "test_n_clusters_used": int(len(unique_t)),
    "test_reconstruction_mse_aggregate": test_mse_agg,
    "median_channel_r2": float(np.median(per_channel_r2)),
    "n_channels_r2_negative": int((per_channel_r2 < 0).sum()),
    "by_group": by_group,
}
with open(RESULT_PATH, "w") as f:
    json.dump(result, f, indent=2)

print("\n" + "=" * 60)
print("CRBM-STYLE ABLATION -- FINAL RESULT")
print("=" * 60)
print(json.dumps(result, indent=2))
print("\nALL_STAGES_COMPLETE")
