"""Checkpointed rerun of ablation_rtdbn.py, fixing the silhouette-score bug
Nick flagged (unseeded sample_size=1000 -> seeded sample_size=5000, matching
the primary pipeline's convention in dev_repo_pipeline.py). The original
script trains 6 unique (T, n_hidden) configs in one uninterrupted process
with no resume capability, which doesn't fit the sandbox's ~163s per-call
wall-clock cap. This version checkpoints per-epoch, per-config, exactly like
gen_fig1.py's train_checkpointed pattern, so it can be resumed across many
calls and only the fixed silhouette computation replaces the original logic
-- data split, scaler, model config, and training procedure are byte-for-byte
identical to ablation_rtdbn.py.
"""
import csv
import json
import time
import glob
import os
import sys
import logging
logging.disable(logging.CRITICAL)

import numpy as np
import torch
from scipy.stats import entropy
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM")
from sit_fuse_rtrbm.temporal.rtdbn import RTDBN
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as _RTV
_RTV.negative_particle = os.environ.get("NEGP", "mean")
_SUF = os.environ.get("OUTSUF", "")
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset

REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
os.chdir(REPO)

DATA_DIR = "data/reach_fixed_biased_100"
OUT_DIR = "experiments/signfix_rerun/ablation_biased_100" + _SUF
N_VISIBLE = 80
N_CLUSTERS = 10
BATCH_SIZE = 32
WARMUP_EPOCHS = 15
FULL_EPOCHS = 15
TOTAL_EPOCHS = WARMUP_EPOCHS + FULL_EPOCHS
ENCODER_LR = 0.001
SEED = 42
TIME_BUDGET_S = int(os.environ.get("TIME_BUDGET_S", "100"))
os.makedirs(OUT_DIR, exist_ok=True)

CONFIGS = [(10, 64), (20, 64), (30, 64), (40, 64), (20, 32), (20, 128)]

all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
print(f"Found {len(all_files)} episodes", flush=True)

np.random.seed(SEED)
indices = np.random.permutation(len(all_files))
train_files = [all_files[i] for i in indices[:70]]
val_files = [all_files[i] for i in indices[70:85]]

scaler = StandardScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))


def _window_single_trial(data, targets, seq_len):
    n_timesteps, n_features = data.shape
    n_sequences = n_timesteps - seq_len + 1
    sequences = np.zeros((n_sequences, seq_len, n_features), dtype=np.float32)
    seq_targets = []
    for i in range(n_sequences):
        sequences[i] = data[i:i + seq_len]
        seq_targets.append(targets[i + seq_len - 1])
    return sequences, np.array(seq_targets)


def build_dataset(files, seq_len, do_shuffle):
    all_sequences, all_seq_targets = [], []
    for i, fpath in enumerate(files):
        ep = scaler.transform(np.load(fpath).astype(np.float32))
        targets = np.array([(i, t) for t in range(len(ep))])
        seqs, seq_targets = _window_single_trial(ep, targets, seq_len)
        all_sequences.append(seqs)
        all_seq_targets.append(seq_targets)
    sequences = np.concatenate(all_sequences, axis=0)
    seq_targets = np.concatenate(all_seq_targets, axis=0)
    if do_shuffle:
        order = np.random.permutation(len(sequences))
        sequences = sequences[order]
        seq_targets = seq_targets[order]
    ds = SFTemporalDataset()
    ds.data_full = sequences
    ds.targets_full = seq_targets
    ds.seq_len = seq_len
    ds.transform = None
    return ds


START = time.time()


def run_config(seq_len, n_hidden):
    tag = f"T{seq_len}_nh{n_hidden}"
    result_path = os.path.join(OUT_DIR, f"result_{tag}.json")
    if os.path.exists(result_path):
        with open(result_path) as f:
            r = json.load(f)
        print(f"[skip] {tag} already complete: MSE={r['final_mse']:.2f} "
              f"silhouette={r['silhouette']:.4f}", flush=True)
        return r

    mpath = os.path.join(OUT_DIR, f"_model_{tag}.pt")
    hpath = os.path.join(OUT_DIR, f"_history_{tag}.json")

    train_ds = build_dataset(train_files, seq_len, do_shuffle=True)
    all_ds = build_dataset(train_files + val_files, seq_len, do_shuffle=False)

    if os.path.exists(hpath):
        with open(hpath) as f:
            hist = json.load(f)
        model = torch.load(mpath, map_location="cpu", weights_only=False)
        start_epoch = hist["epoch"]
        print(f"[resume] {tag} at epoch {start_epoch}/{TOTAL_EPOCHS}", flush=True)
    else:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        model = RTDBN(
            model=("variance_gaussian",), n_visible=N_VISIBLE, n_hidden=(n_hidden,),
            steps=(1,), learning_rate=(ENCODER_LR,), momentum=(0.0,), decay=(0.0,),
            temperature=(1.0,), use_gpu=False, n_clusters=N_CLUSTERS,
        )
        hist = {"epoch": 0, "mse": []}
        start_epoch = 0
        print(f"[start] {tag}", flush=True)

    for epoch in range(start_epoch, TOTAL_EPOCHS):
        model.models[0].sigma.requires_grad_(epoch >= WARMUP_EPOCHS)
        model.models[0].fit(train_ds, batch_size=BATCH_SIZE, epochs=1)
        hist["epoch"] = epoch + 1
        hist["mse"].append(float(model.models[0].history["mse"][-1]))
        torch.save(model, mpath + '.tmp'); os.replace(mpath + '.tmp', mpath)
        with open(hpath, "w") as f:
            json.dump(hist, f)
        elapsed = time.time() - START
        if elapsed > TIME_BUDGET_S and epoch + 1 < TOTAL_EPOCHS:
            print(f"  [checkpoint] {tag} epoch {epoch+1}/{TOTAL_EPOCHS} "
                  f"(MSE {hist['mse'][-1]:.2f}), stopping for time budget", flush=True)
            return None

    print(f"  {tag} training complete: final MSE {hist['mse'][-1]:.2f}", flush=True)

    # ── Downstream: embeddings, k-means, FIXED silhouette ──────────────────
    all_embeddings, _ = model.get_cluster_assignments(all_ds, batch_size=BATCH_SIZE)
    emb_np = all_embeddings.numpy()

    km = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
    assignments = km.fit_predict(emb_np)
    unique, counts = np.unique(assignments, return_counts=True)
    n_clusters_used = len(unique)

    if n_clusters_used > 1:
        # FIX (Nick's flagged bug): seeded, larger sample -- matches
        # dev_repo_pipeline.py's convention (sample_size=5000, random_state=SEED)
        # instead of the original's unseeded sample_size=1000.
        sil = silhouette_score(emb_np, assignments,
                               sample_size=min(5000, len(emb_np)), random_state=SEED)
    else:
        sil = -1.0

    probs = counts / counts.sum()
    dist_entropy = entropy(probs)
    normalized_entropy = dist_entropy / np.log(N_CLUSTERS)

    result = {
        "seq_len": seq_len, "n_hidden": n_hidden,
        "final_mse": float(hist["mse"][-1]), "first_mse": float(hist["mse"][0]),
        "silhouette": float(sil), "n_clusters_used": int(n_clusters_used),
        "normalized_entropy": float(normalized_entropy),
        "min_cluster_size": int(counts.min()), "max_cluster_size": int(counts.max()),
        "n_sequences": len(emb_np),
    }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  {tag}: silhouette={sil:.4f} entropy={normalized_entropy:.4f} "
          f"clusters={n_clusters_used}/{N_CLUSTERS}", flush=True)

    try:
        os.remove(mpath)
        os.remove(hpath)
    except OSError:
        pass

    return result


_sub = os.environ.get("CFG_SUBSET")
if _sub:
    _idx = [int(i) for i in _sub.split(",")]
    for _i in _idx:
        if run_config(*CONFIGS[_i]) is None:
            print("[budget] stopping for this call, rerun to resume", flush=True)
            sys.exit(0)
    print("SUBSET_DONE", flush=True)
    sys.exit(0)

results = {}
for seq_len, n_hidden in CONFIGS:
    r = run_config(seq_len, n_hidden)
    if r is None:
        print("[budget] stopping for this call, rerun to resume", flush=True)
        sys.exit(0)
    results[(seq_len, n_hidden)] = r

# ── All configs done -- print final table + save CSV ────────────────────────
print("\n" + "=" * 55)
print("ABLATION SUMMARY (fixed silhouette, seeded+5000-sample)")
print("=" * 55)

print("\nSeq_len ablation (n_hidden=64):")
print(f"{'seq_len':>8} {'final_MSE':>10} {'silhouette':>11} {'entropy':>8} {'clusters':>9}")
print("-" * 55)
for sl in [10, 20, 30, 40]:
    r = results[(sl, 64)]
    print(f"{sl:>8} {r['final_mse']:>10.2f} {r['silhouette']:>11.4f} "
          f"{r['normalized_entropy']:>8.4f} {r['n_clusters_used']:>9}")

print("\nn_hidden ablation (seq_len=20):")
print(f"{'n_hidden':>8} {'final_MSE':>10} {'silhouette':>11} {'entropy':>8} {'clusters':>9}")
print("-" * 55)
for nh in [32, 64, 128]:
    r = results[(20, nh)]
    print(f"{nh:>8} {r['final_mse']:>10.2f} {r['silhouette']:>11.4f} "
          f"{r['normalized_entropy']:>8.4f} {r['n_clusters_used']:>9}")

fields = ["seq_len", "n_hidden", "first_mse", "final_mse", "silhouette",
          "n_clusters_used", "normalized_entropy", "min_cluster_size",
          "max_cluster_size", "n_sequences"]
with open(os.path.join(OUT_DIR, "ablation_seq_len_fixed.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for sl in [10, 20, 30, 40]:
        w.writerow({k: results[(sl, 64)][k] for k in fields})
with open(os.path.join(OUT_DIR, "ablation_n_hidden_fixed.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for nh in [32, 64, 128]:
        w.writerow({k: results[(20, nh)][k] for k in fields})

print(f"\nAll results saved to: {OUT_DIR}/ (ablation_seq_len_fixed.csv, ablation_n_hidden_fixed.csv)")
print("ALL_CONFIGS_COMPLETE", flush=True)
