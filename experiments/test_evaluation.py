"""Held-out test split evaluation for the final RTDBN model."""
import argparse
from scipy.stats import entropy as scipy_entropy
from sit_fuse_rtrbm.temporal.rtdbn import RTDBN
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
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

# ── CLI ──────────────────────────────────────────────────────────────────────
# Default points at the pinned, momentum-biased-policy 100-episode dataset --
# NOT the old data/reach_fixed (pre-pin, 78-dim, pure-random-policy dataset,
# stale relative to every other current result; see
# notes/STANDARDSCALER_FIX_RESOLUTION.md). Pass --data_dir
# data/reach_fixed_biased_1000 (with --n_visible 80, already the default) to
# run at the paper's 1000-episode scale instead.
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", type=str, default="data/reach_fixed_biased_100")
parser.add_argument("--out_dir", type=str, default="experiments/test_evaluation")
parser.add_argument("--n_visible", type=int, default=80)
args = parser.parse_args()

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR = args.data_dir
OUT_DIR = args.out_dir
SEQ_LEN = 20
N_VISIBLE = args.n_visible
N_HIDDEN = 64
N_CLUSTERS = 10
BATCH_SIZE = 32
WARMUP_EPOCHS = 15
FULL_EPOCHS = 15
ENCODER_LR = 0.001
SEED = 42
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load all files, 70/15/15 split by episode generalized to any N ───────────
all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
print(f"Found {len(all_files)} episodes")

np.random.seed(SEED)
torch.manual_seed(SEED)
indices = np.random.permutation(len(all_files))
n_train = int(len(all_files) * 0.70)
n_val = int(len(all_files) * 0.85)
train_files = [all_files[i] for i in indices[:n_train]]
val_files = [all_files[i] for i in indices[n_train:n_val]]
test_files = [all_files[i] for i in indices[n_val:]]  # NEVER TOUCHED UNTIL NOW

print(f"Split: {len(train_files)} train / {len(val_files)} val / "
      f"{len(test_files)} test")

# ── Scale ─────────────────────────────────────────────────────────────────────
# StandardScaler, not MinMax: RTVarianceGaussianRBM's learned per-feature sigma
# needs zero-mean/unit-variance data to actually differentiate across channels
# -- see notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70. Fit on train only.
scaler = StandardScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))
print("Scaler fitted on training data only.")


def _window_single_trial(data, targets, seq_len):
    """Windows one episode in isolation -- see the boundary-safety note below."""
    n_timesteps, n_features = data.shape
    n_sequences = n_timesteps - seq_len + 1
    sequences = np.zeros((n_sequences, seq_len, n_features), dtype=np.float32)
    seq_targets = []
    for i in range(n_sequences):
        sequences[i] = data[i:i + seq_len]
        seq_targets.append(targets[i + seq_len - 1])
    return sequences, np.array(seq_targets)


def load_and_scale(files, scaler, seq_len, do_shuffle):
    # Windows each episode separately before concatenating, so no window
    # spans two episodes. SFTemporalDataset.init_from_array's own
    # __make_sequences__ windows across the FULL concatenated array with no
    # per-episode boundary awareness -- it was silently producing windows
    # that splice the tail of one episode to the head of the next. Matches
    # the boundary-safe windowing ablation_rtdbn.py already uses (and that
    # task #65 established for the walk-data pipeline); this script hadn't
    # been updated to match until now.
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


train_ds = load_and_scale(train_files, scaler, SEQ_LEN, do_shuffle=True)
val_ds = load_and_scale(val_files,   scaler, SEQ_LEN, do_shuffle=False)
test_ds = load_and_scale(test_files,  scaler, SEQ_LEN, do_shuffle=False)
all_train_val_ds = load_and_scale(
    train_files + val_files, scaler, SEQ_LEN, do_shuffle=False
)

print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, "
      f"Test: {len(test_ds)} sequences")

# ── Train final model ─────────────────────────────────────────────────────────
print(f"\nTraining final model "
      f"({WARMUP_EPOCHS} warmup + {FULL_EPOCHS} full epochs)...")

model = RTDBN(
    model=("variance_gaussian",),
    n_visible=N_VISIBLE,
    n_hidden=(N_HIDDEN,),
    steps=(1,),
    learning_rate=(ENCODER_LR,),
    momentum=(0.0,),
    decay=(0.0,),
    temperature=(1.0,),
    use_gpu=False,
    n_clusters=N_CLUSTERS,
)

model.models[0].sigma.requires_grad_(False)
model.models[0].fit(train_ds, batch_size=BATCH_SIZE, epochs=WARMUP_EPOCHS)
warmup_mse = model.models[0].history["mse"][-1]

model.models[0].sigma.requires_grad_(True)
model.models[0].fit(train_ds, batch_size=BATCH_SIZE, epochs=FULL_EPOCHS)
final_train_mse = model.models[0].history["mse"][-1]
print(f"Warmup MSE: {warmup_mse:.4f}, Final train MSE: {final_train_mse:.4f}")

# ── Reconstruction MSE on test split ─────────────────────────────────────────
print("\nEvaluating reconstruction MSE on test split...")
test_mse, test_recon = model.models[0].reconstruct(test_ds)
print(f"Test reconstruction MSE: {test_mse:.4f}")

# ── Extract embeddings: train+val (to fit k-means) and test ──────────────────
print("\nExtracting embeddings...")
train_val_emb, _ = model.get_cluster_assignments(
    all_train_val_ds, batch_size=BATCH_SIZE
)
test_emb, _ = model.get_cluster_assignments(test_ds, batch_size=BATCH_SIZE)

train_val_np = train_val_emb.numpy()
test_np = test_emb.numpy()

print(f"Train+val embeddings: {train_val_np.shape}")
print(f"Test embeddings:      {test_np.shape}")

# ── Fit k-means on train+val, predict on test ────────────────────────────────
# CRITICAL: fit on train+val, predict on test -- no leakage
print("\nFitting k-means on train+val embeddings...")
km = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
km.fit(train_val_np)
print(f"K-means inertia (train+val): {km.inertia_:.4f}")

# Predict test cluster assignments using train+val centroids
test_assignments = km.predict(test_np)

# ── Test split metrics ────────────────────────────────────────────────────────
unique, counts = np.unique(test_assignments, return_counts=True)
n_clusters_used = len(unique)

# Silhouette on test embeddings with test assignments
if n_clusters_used > 1:
    test_sil = silhouette_score(test_np, test_assignments, random_state=SEED)
else:
    test_sil = -1.0

# Normalized entropy
probs = counts / counts.sum()
test_entropy = scipy_entropy(probs) / np.log(N_CLUSTERS)

print(f"\nTest split results:")
print(f"  Reconstruction MSE:       {test_mse:.4f}")
print(f"  Silhouette score:         {test_sil:.4f}")
print(f"  Normalized entropy:       {test_entropy:.4f}")
print(f"  Clusters used:            {n_clusters_used}/{N_CLUSTERS}")
print(f"\nTest cluster distribution:")
for c, n in zip(unique, counts):
    print(f"  Cluster {c:2d}: {n:4d} sequences "
          f"({100*n/len(test_assignments):.1f}%)")

# ── Compare train+val vs test metrics ────────────────────────────────────────
train_val_assignments = km.labels_
train_val_sil = silhouette_score(
    train_val_np, train_val_assignments,
    sample_size=min(5000, len(train_val_np)),
    random_state=SEED
)
print(f"\nTrain+val silhouette: {train_val_sil:.4f}")
print(f"Test silhouette:      {test_sil:.4f}")
print(f"Difference:           {abs(train_val_sil - test_sil):.4f} "
      f"({'similar' if abs(train_val_sil - test_sil) < 0.05 else 'notable gap'})")

# ── Plot: Test cluster distribution ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(unique, counts, color="steelblue", alpha=0.8)
ax.set_xlabel("Cluster")
ax.set_ylabel("Number of sequences")
ax.set_title(f"Test Split Cluster Distribution — RTDBN\n"
             f"({len(test_assignments)} sequences from {len(test_files)} "
             f"held-out episodes)")
ax.set_xticks(range(N_CLUSTERS))
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "test_cluster_distribution.png"), dpi=120)
plt.close()
print("\nSaved: test_cluster_distribution.png")

# ── Plot: Example test sequences per cluster ──────────────────────────────────
top_clusters = unique[np.argsort(counts)[::-1]][:3]
colors_plot = plt.cm.Set2(np.linspace(0, 1, 5))

fig, axes = plt.subplots(3, 4, figsize=(14, 9))
fig.suptitle("Test split: example sequences per cluster — first 4 features\n"
             "(held-out episodes, never seen during training)", fontsize=10)

for row_idx, cluster_id in enumerate(top_clusters):
    cluster_mask = test_assignments == cluster_id
    cluster_indices = np.where(cluster_mask)[0]
    n_examples = min(5, len(cluster_indices))
    example_indices = cluster_indices[:n_examples]

    for feat_idx in range(4):
        ax = axes[row_idx, feat_idx]
        for ex_idx, seq_idx in enumerate(example_indices):
            seq, _ = test_ds[int(seq_idx)]
            ax.plot(seq[:, feat_idx], color=colors_plot[ex_idx],
                    alpha=0.7, linewidth=1.2)
        ax.set_title(f"Cluster {cluster_id}, feat {feat_idx}", fontsize=8)
        ax.tick_params(labelsize=7)
        if feat_idx == 0:
            ax.set_ylabel(
                f"Cluster {cluster_id}\n({counts[unique==cluster_id][0]} seqs)",
                fontsize=7
            )

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "test_cluster_examples.png"), dpi=120)
plt.close()
print("Saved: test_cluster_examples.png")

# ── Final summary ─────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"Test split evaluation complete.")
print(f"  Train MSE (final):            {final_train_mse:.4f}")
print(f"  Test reconstruction MSE:      {test_mse:.4f}")
print(f"  Train+val silhouette:         {train_val_sil:.4f}")
print(f"  Test silhouette:              {test_sil:.4f}")
print(f"  Test normalized entropy:      {test_entropy:.4f}")
print(f"  Test clusters used:           {n_clusters_used}/{N_CLUSTERS}")
print(f"  Test episodes (held-out):     {len(test_files)}")
print(f"  Test sequences:               {len(test_assignments)}")
print(f"{'='*55}")
