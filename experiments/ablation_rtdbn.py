"""Ablation study for RTDBN on myoArmReachFixed-v0: varies seq_len and n_hidden."""
import csv
from sit_fuse_rtrbm.temporal.rtdbn import RTDBN
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
from scipy.stats import entropy
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib
import torch
import numpy as np
import glob
import os
import logging
logging.disable(logging.CRITICAL)

matplotlib.use("Agg")


# ── Fixed config ──────────────────────────────────────────────────────────────
# Rerun on the pinned, momentum-biased-policy dataset (myosuite==2.12.2,
# gymnasium==1.2.3, 80-dim observation) -- the old reach_fixed data this
# script originally pointed at is the pre-pin, 78-dim, pure-random-policy
# dataset and is stale relative to every other PLOS-track result. Using the
# 100-episode scale here (not 1000) because the train/val/test split below
# is hardcoded to indices[:70]/[70:85]/[85:] -- i.e. it assumes exactly 100
# episodes on disk. reach_fixed_biased_100 has exactly 100 episodes at
# (151, 80), confirmed before wiring this in.
DATA_DIR = "data/reach_fixed_biased_100"
# new dir -- does not overwrite the old (stale-data) ablation_*.csv/png artifacts already in experiments/ablation/
OUT_DIR = "experiments/ablation_biased_100"
N_VISIBLE = 80
N_CLUSTERS = 10
BATCH_SIZE = 32
WARMUP_EPOCHS = 15
FULL_EPOCHS = 15
ENCODER_LR = 0.001
SEED = 42
os.makedirs(OUT_DIR, exist_ok=True)

# ── Ablation ranges ───────────────────────────────────────────────────────────
SEQ_LENS = [10, 20, 30, 40]
N_HIDDENS = [32, 64, 128]

# ── Load and split data ───────────────────────────────────────────────────────
all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
print(f"Found {len(all_files)} episodes")

np.random.seed(SEED)
indices = np.random.permutation(len(all_files))
train_files = [all_files[i] for i in indices[:70]]
val_files = [all_files[i] for i in indices[70:85]]
test_files = [all_files[i] for i in indices[85:]]

# Fit scaler once on train data -- reused across all ablation runs.
# StandardScaler (zero-mean/unit-variance), not MinMax: RTVarianceGaussianRBM's
# learned per-feature sigma needs data on this convention to actually
# differentiate across channels -- see notes/MSE_VS_R2_MODEL_COMPARISON.md,
# task #70. Confirmed at paper-fidelity config: median R^2 -0.037 -> 0.211,
# 0/78 channels failing the predict-the-mean baseline.
scaler = StandardScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))
print("Scaler fitted on training data only.")

# ── Helper: build dataset for a given seq_len ─────────────────────────────────
# Windows each episode separately before concatenating, so no window spans
# two episodes (unlike init_from_array on a concatenated array).


def _window_single_trial(data, targets, seq_len):
    n_timesteps, n_features = data.shape
    n_sequences = n_timesteps - seq_len + 1
    sequences = np.zeros((n_sequences, seq_len, n_features), dtype=np.float32)
    seq_targets = []
    for i in range(n_sequences):
        sequences[i] = data[i:i + seq_len]
        seq_targets.append(targets[i + seq_len - 1])
    return sequences, np.array(seq_targets)


def build_dataset(files, scaler, seq_len, do_shuffle):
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
    # __getitem__ reads self.transform unconditionally; not set by the
    # manual construction above, so it must be set explicitly here.
    ds.transform = None
    return ds

# ── Helper: run one ablation configuration ────────────────────────────────────


def run_config(seq_len, n_hidden, run_id):
    print(f"\n{'='*55}")
    print(f"  Run {run_id}: seq_len={seq_len}, n_hidden={n_hidden}")
    print(f"{'='*55}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_ds = build_dataset(train_files, scaler, seq_len, do_shuffle=True)
    val_ds = build_dataset(val_files,   scaler, seq_len, do_shuffle=False)
    all_ds = build_dataset(
        train_files + val_files, scaler, seq_len, do_shuffle=False
    )

    print(f"  Train: {len(train_ds)} sequences, Val: {len(val_ds)} sequences")

    # Build model
    model = RTDBN(
        model=("variance_gaussian",),
        n_visible=N_VISIBLE,
        n_hidden=(n_hidden,),
        steps=(1,),
        learning_rate=(ENCODER_LR,),
        momentum=(0.0,),
        decay=(0.0,),
        temperature=(1.0,),
        use_gpu=False,
        n_clusters=N_CLUSTERS,
    )

    # Phase 1: warmup (sigma frozen)
    model.models[0].sigma.requires_grad_(False)
    model.models[0].fit(train_ds, batch_size=BATCH_SIZE, epochs=WARMUP_EPOCHS)

    # Phase 2: full training (sigma learning)
    model.models[0].sigma.requires_grad_(True)
    model.models[0].fit(train_ds, batch_size=BATCH_SIZE, epochs=FULL_EPOCHS)

    final_mse = model.models[0].history["mse"][-1]
    first_mse = model.models[0].history["mse"][0]
    print(f"  Encoder MSE: {first_mse:.2f} -> {final_mse:.2f}")

    # Extract embeddings
    all_embeddings, _ = model.get_cluster_assignments(
        all_ds, batch_size=BATCH_SIZE)
    emb_np = all_embeddings.numpy()

    # K-means clustering
    km = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
    assignments = km.fit_predict(emb_np)

    # Cluster distribution
    unique, counts = np.unique(assignments, return_counts=True)
    n_clusters_used = len(unique)

    # Silhouette score (quantitative clustering quality metric)
    # Requires at least 2 clusters and fewer samples than n_samples-1
    if n_clusters_used > 1:
        sil = silhouette_score(emb_np, assignments,
                               sample_size=min(5000, len(emb_np)), random_state=SEED)
    else:
        sil = -1.0  # degenerate: all in one cluster

    # Cluster distribution entropy (higher = more balanced)
    probs = counts / counts.sum()
    dist_entropy = entropy(probs)
    max_entropy = np.log(N_CLUSTERS)  # entropy if perfectly balanced
    # 0 = collapsed, 1 = perfectly balanced
    normalized_entropy = dist_entropy / max_entropy

    print(f"  Clusters used: {n_clusters_used}/{N_CLUSTERS}")
    print(f"  Silhouette score: {sil:.4f}")
    print(f"  Cluster entropy (normalized): {normalized_entropy:.4f}")
    print(
        f"  Cluster sizes: min={counts.min()}, max={counts.max()}, mean={counts.mean():.0f}")

    return {
        "seq_len": seq_len,
        "n_hidden": n_hidden,
        "final_mse": float(final_mse),
        "first_mse": float(first_mse),
        "mse_improvement": float(first_mse - final_mse),
        "silhouette": float(sil),
        "n_clusters_used": int(n_clusters_used),
        "normalized_entropy": float(normalized_entropy),
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "n_sequences": len(emb_np),
        "mse_history": model.models[0].history["mse"],
    }


# ── Run ablation 1: vary seq_len (fix n_hidden=64) ───────────────────────────
print("\n" + "="*55)
print("ABLATION 1: Varying seq_len (n_hidden=64 fixed)")
print("="*55)

seq_len_results = []
for i, sl in enumerate(SEQ_LENS):
    result = run_config(seq_len=sl, n_hidden=64, run_id=f"1.{i+1}")
    seq_len_results.append(result)

# ── Run ablation 2: vary n_hidden (fix seq_len=20) ───────────────────────────
print("\n" + "="*55)
print("ABLATION 2: Varying n_hidden (seq_len=20 fixed)")
print("="*55)

n_hidden_results = []
for i, nh in enumerate(N_HIDDENS):
    # Skip seq_len=20, n_hidden=64 if already run (reuse result)
    if nh == 64:
        existing = next(
            (r for r in seq_len_results if r["seq_len"] == 20 and r["n_hidden"] == 64), None)
        if existing:
            print(f"\n  Reusing seq_len=20, n_hidden=64 result from Ablation 1")
            n_hidden_results.append(existing)
            continue
    result = run_config(seq_len=20, n_hidden=nh, run_id=f"2.{i+1}")
    n_hidden_results.append(result)

# ── Save results as CSV ───────────────────────────────────────────────────────


def save_csv(results, filename, fields):
    fpath = os.path.join(OUT_DIR, filename)
    with open(fpath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fields})
    print(f"Saved: {fpath}")


fields = ["seq_len", "n_hidden", "first_mse", "final_mse",
          "mse_improvement", "silhouette", "n_clusters_used",
          "normalized_entropy", "min_cluster_size", "max_cluster_size",
          "n_sequences"]

save_csv(seq_len_results,  "ablation_seq_len.csv",  fields)
save_csv(n_hidden_results, "ablation_n_hidden.csv", fields)

# ── Plot 1: seq_len ablation ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Ablation: varying seq_len (n_hidden=64 fixed)", fontsize=11)

seq_lens_x = [r["seq_len"] for r in seq_len_results]
mse_vals = [r["final_mse"] for r in seq_len_results]
sil_vals = [r["silhouette"] for r in seq_len_results]
entr_vals = [r["normalized_entropy"] for r in seq_len_results]

axes[0].plot(seq_lens_x, mse_vals, "o-", color="green", linewidth=2)
axes[0].set_xlabel("seq_len")
axes[0].set_ylabel("Final encoder MSE")
axes[0].set_title("Reconstruction quality")
axes[0].grid(True, alpha=0.3)

axes[1].plot(seq_lens_x, sil_vals, "o-", color="steelblue", linewidth=2)
axes[1].set_xlabel("seq_len")
axes[1].set_ylabel("Silhouette score")
axes[1].set_title("Clustering quality\n(higher = better separated)")
axes[1].grid(True, alpha=0.3)

axes[2].plot(seq_lens_x, entr_vals, "o-", color="darkorange", linewidth=2)
axes[2].set_xlabel("seq_len")
axes[2].set_ylabel("Normalized cluster entropy")
axes[2].set_title("Cluster balance\n(higher = more balanced)")
axes[2].set_ylim(0, 1)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ablation_seq_len.png"), dpi=120)
plt.close()
print("Saved: ablation_seq_len.png")

# ── Plot 2: n_hidden ablation ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Ablation: varying n_hidden (seq_len=20 fixed)", fontsize=11)

n_hiddens_x = [r["n_hidden"] for r in n_hidden_results]
mse_vals2 = [r["final_mse"] for r in n_hidden_results]
sil_vals2 = [r["silhouette"] for r in n_hidden_results]
entr_vals2 = [r["normalized_entropy"] for r in n_hidden_results]

axes[0].plot(n_hiddens_x, mse_vals2, "o-", color="green", linewidth=2)
axes[0].set_xlabel("n_hidden")
axes[0].set_ylabel("Final encoder MSE")
axes[0].set_title("Reconstruction quality")
axes[0].grid(True, alpha=0.3)

axes[1].plot(n_hiddens_x, sil_vals2, "o-", color="steelblue", linewidth=2)
axes[1].set_xlabel("n_hidden")
axes[1].set_ylabel("Silhouette score")
axes[1].set_title("Clustering quality\n(higher = better separated)")
axes[1].grid(True, alpha=0.3)

axes[2].plot(n_hiddens_x, entr_vals2, "o-", color="darkorange", linewidth=2)
axes[2].set_xlabel("n_hidden")
axes[2].set_ylabel("Normalized cluster entropy")
axes[2].set_title("Cluster balance\n(higher = more balanced)")
axes[2].set_ylim(0, 1)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ablation_n_hidden.png"), dpi=120)
plt.close()
print("Saved: ablation_n_hidden.png")

# ── Plot 3: MSE training curves for all seq_len configs ──────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
colors = plt.cm.viridis(np.linspace(0, 0.9, len(SEQ_LENS)))
for r, color in zip(seq_len_results, colors):
    history = r["mse_history"]
    ax.plot(range(1, len(history)+1), history,
            label=f"seq_len={r['seq_len']}", color=color, linewidth=2)
ax.axvline(x=WARMUP_EPOCHS, color="gray", linestyle="--",
           alpha=0.5, label="sigma unfrozen")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE")
ax.set_title("Training curves: varying seq_len (n_hidden=64)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ablation_seq_len_curves.png"), dpi=120)
plt.close()
print("Saved: ablation_seq_len_curves.png")

# ── Plot 4: MSE training curves for all n_hidden configs ─────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
colors = plt.cm.plasma(np.linspace(0, 0.9, len(N_HIDDENS)))
for r, color in zip(n_hidden_results, colors):
    history = r["mse_history"]
    ax.plot(range(1, len(history)+1), history,
            label=f"n_hidden={r['n_hidden']}", color=color, linewidth=2)
ax.axvline(x=WARMUP_EPOCHS, color="gray", linestyle="--",
           alpha=0.5, label="sigma unfrozen")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE")
ax.set_title("Training curves: varying n_hidden (seq_len=20)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ablation_n_hidden_curves.png"), dpi=120)
plt.close()
print("Saved: ablation_n_hidden_curves.png")

# ── Final summary table ───────────────────────────────────────────────────────
print(f"\n{'='*55}")
print("ABLATION SUMMARY")
print(f"{'='*55}")

print("\nSeq_len ablation (n_hidden=64):")
print(f"{'seq_len':>8} {'final_MSE':>10} {'silhouette':>11} {'entropy':>8} {'clusters':>9}")
print("-" * 55)
for r in seq_len_results:
    print(f"{r['seq_len']:>8} {r['final_mse']:>10.2f} {r['silhouette']:>11.4f} "
          f"{r['normalized_entropy']:>8.4f} {r['n_clusters_used']:>9}")

print("\nn_hidden ablation (seq_len=20):")
print(f"{'n_hidden':>8} {'final_MSE':>10} {'silhouette':>11} {'entropy':>8} {'clusters':>9}")
print("-" * 55)
for r in n_hidden_results:
    print(f"{r['n_hidden']:>8} {r['final_mse']:>10.2f} {r['silhouette']:>11.4f} "
          f"{r['normalized_entropy']:>8.4f} {r['n_clusters_used']:>9}")

print(f"\nAll results saved to: {OUT_DIR}/")
