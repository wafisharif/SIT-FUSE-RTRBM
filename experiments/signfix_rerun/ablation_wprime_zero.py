"""W'=0 ablation, Nick's explicitly-required minimum baseline: "At minimum,
the paper must include the W'=0 ablation. Without it, the key premise,
temporal recurrence matters, has not been empirically tested."

This trains the SAME RTVarianceGaussianRBM (n_v=80, n_h=64, T=20, 30 epochs,
15-epoch sigma warmup, same seed/data/optimizer/batch_size as the paper's
canonical model), with exactly one change: the recurrent weight matrix
W_prime is zeroed and frozen (requires_grad=False) immediately after
construction, before any training happens, and stays exactly zero throughout
(verified by assertion every epoch). Concretely, this means the hidden bias
at every timestep is just the plain bias b (recurrent_bias = h_prev @
W_prime.T + b = b when W_prime=0), so h_prev's value never affects the
model's behavior at all -- the model degenerates exactly to a per-frame,
non-recurrent Gaussian RBM with learned variance, applied independently to
each frame and then mean-pooled over the window, same as the rest of the
pipeline. This also directly answers Nick's "Row 1: non-temporal
representation" baseline (same architecture minus the recurrent link, same
pooling, same k-means pipeline) -- one ablation covers both his Row 1 and
Row 6 asks.

Same evaluation suite as the main paper's numbers, for an apples-to-apples
comparison: final/first MSE, per-channel R^2 on held-out test data
(mirrors gen_normalized_mse.py), k=10 clustering (silhouette with the FIXED
seeded/5000-sample convention, entropy, PCA variance ratio) on train+val,
and test-split generalization (silhouette, MSE) using centroids fit on
train+val, exactly mirroring the structure of dev_repo_pipeline.py.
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
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset

DATA_DIR = "data/reach_fixed_biased_100"
OUT_DIR = "experiments/signfix_rerun/ablation_wprime0" + _SUF
N_VISIBLE = 80
N_HIDDEN = 64
SEQ_LEN = 20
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

# ── Data: identical split/scaler/windowing to the canonical pipeline ────────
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

# ── Stage 1: train, W_prime zeroed and frozen ────────────────────────────────
if os.path.exists(HIST_PATH):
    with open(HIST_PATH) as f:
        hist = json.load(f)
    model = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    start_epoch = hist["epoch"]
    print(f"[resume] at epoch {start_epoch}/{TOTAL_EPOCHS}", flush=True)
    # Sanity check on resume: W_prime must still be exactly zero.
    assert torch.all(model.models[0].W_prime == 0).item(), "W_prime drifted from zero on resume!"
else:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = RTDBN(
        model=("variance_gaussian",), n_visible=N_VISIBLE, n_hidden=(N_HIDDEN,),
        steps=(1,), learning_rate=(ENCODER_LR,), momentum=(0.0,), decay=(0.0,),
        temperature=(1.0,), use_gpu=False, n_clusters=N_CLUSTERS,
    )
    with torch.no_grad():
        model.models[0].W_prime.zero_()
    model.models[0].W_prime.requires_grad_(False)
    assert torch.all(model.models[0].W_prime == 0).item()
    assert not model.models[0].W_prime.requires_grad
    hist = {"epoch": 0, "mse": []}
    start_epoch = 0
    print("[start] W'=0 ablation: W_prime zeroed and frozen, verified.", flush=True)

for epoch in range(start_epoch, TOTAL_EPOCHS):
    model.models[0].sigma.requires_grad_(epoch >= WARMUP_EPOCHS)
    model.models[0].fit(train_ds, batch_size=BATCH_SIZE, epochs=1)
    # Re-verify every epoch -- if this assertion ever fails, the ablation is invalid.
    assert torch.all(model.models[0].W_prime == 0).item(), \
        f"W_prime became nonzero at epoch {epoch+1} -- ablation invalid, stopping."
    hist["epoch"] = epoch + 1
    hist["mse"].append(float(model.models[0].history["mse"][-1]))
    torch.save(model, MODEL_PATH + '.tmp'); os.replace(MODEL_PATH + '.tmp', MODEL_PATH)
    with open(HIST_PATH, "w") as f:
        json.dump(hist, f)
    elapsed = time.time() - START
    if elapsed > TIME_BUDGET_S and epoch + 1 < TOTAL_EPOCHS:
        print(f"  [checkpoint] epoch {epoch+1}/{TOTAL_EPOCHS} (MSE {hist['mse'][-1]:.2f}), "
              f"stopping for time budget", flush=True)
        sys.exit(0)

print(f"Training complete: first MSE {hist['mse'][0]:.2f} -> final MSE {hist['mse'][-1]:.2f}", flush=True)
print(f"W_prime confirmed exactly zero at every checkpointed epoch (assertions never failed).", flush=True)

# ── Stage 2: full evaluation suite ───────────────────────────────────────────
val_ds = build_dataset(val_files, do_shuffle=False)
trainval_ds = build_dataset(train_files + val_files, do_shuffle=False)
test_ds = build_dataset(test_files, do_shuffle=False)

# Embeddings for clustering (train+val pooled, same convention as the canonical pipeline)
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

# Reconstruction MSE on test (aggregate, as reported in main paper)
test_mse_agg, recon = model.models[0].reconstruct(test_ds)
test_mse_agg = float(test_mse_agg)

# Per-channel normalized MSE / R^2 on test (mirrors gen_normalized_mse.py)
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
    "config": "W_prime=0 (frozen, verified zero every epoch)",
    "n_visible": N_VISIBLE, "n_hidden": N_HIDDEN, "seq_len": SEQ_LEN,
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
print("W'=0 ABLATION -- FINAL RESULT")
print("=" * 60)
print(json.dumps(result, indent=2))
print("\nALL_STAGES_COMPLETE")
