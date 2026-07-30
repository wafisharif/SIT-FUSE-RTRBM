"""
Number-of-clusters analysis for RTDBN on myoArmReachFixed-v0.

Per Nick's direction: check that there's a plateau in cluster quality
as k increases, so we're not just cheating by giving every sequence
its own label. Also check whether our chosen k=10 is actually near
the optimal.

Strategy:
  1. Train the RTVarianceGaussianRBM encoder once (same config as main run)
  2. Extract temporal embeddings for all train+val sequences
  3. Run k-means with k from 2 to 20
  4. For each k, compute:
       - Silhouette score (cluster separation quality)
       - Inertia / WCSS (within-cluster sum of squares, for elbow method)
  5. Plot both curves and identify the plateau / elbow

This is standard cluster analysis methodology per:
  - Rousseeuw (1987) silhouettes paper
  - Thorndike (1953) elbow method
  - sklearn docs on cluster evaluation

We do NOT retrain for each k -- the encoder is fixed after step 1,
and only k-means changes. This is intentional: we want to evaluate
how many natural groupings exist in the learned embedding space,
not how different k values affect the encoder.
"""
import csv
from sit_fuse_rtrbm.temporal.rtdbn import RTDBN
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import matplotlib
import torch
import numpy as np
import glob
import os
import logging
logging.disable(logging.CRITICAL)

matplotlib.use("Agg")


# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR = "data/reach_fixed"
OUT_DIR = "experiments/cluster_analysis"
SEQ_LEN = 20       # best from ablation
N_VISIBLE = 78
N_HIDDEN = 64       # best from ablation
BATCH_SIZE = 32
WARMUP_EPOCHS = 15
FULL_EPOCHS = 15
ENCODER_LR = 0.001
SEED = 42
K_MIN = 2        # start at 2 -- silhouette undefined for k=1
K_MAX = 20       # go up to 20 to clearly show the plateau
N_INIT = 20       # k-means random restarts
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load and split (same as main run) ─────────────────────────────────────────
all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
print(f"Found {len(all_files)} episodes")

np.random.seed(SEED)
torch.manual_seed(SEED)
indices = np.random.permutation(len(all_files))
train_files = [all_files[i] for i in indices[:70]]
val_files = [all_files[i] for i in indices[70:85]]
# test files held out -- not used here

# ── Scale ─────────────────────────────────────────────────────────────────────
scaler = MinMaxScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))
print("Scaler fitted on training data only.")


def load_and_scale(files, scaler, seq_len, do_shuffle):
    all_data, all_targets = [], []
    for i, fpath in enumerate(files):
        ep = scaler.transform(np.load(fpath).astype(np.float32))
        targets = np.array([(i, t) for t in range(len(ep))])
        all_data.append(ep)
        all_targets.append(targets)
    ds = SFTemporalDataset()
    ds.init_from_array(
        np.concatenate(all_data),
        np.concatenate(all_targets),
        seq_len=seq_len,
        do_shuffle=do_shuffle
    )
    return ds


train_ds = load_and_scale(train_files, scaler, SEQ_LEN, do_shuffle=True)
val_ds = load_and_scale(val_files,   scaler, SEQ_LEN, do_shuffle=False)
all_ds = load_and_scale(
    train_files + val_files, scaler, SEQ_LEN, do_shuffle=False
)
print(
    f"Train: {len(train_ds)}, Val: {len(val_ds)}, All: {len(all_ds)} sequences")

# ── Train encoder once ────────────────────────────────────────────────────────
print(
    f"\nTraining encoder ({WARMUP_EPOCHS} warmup + {FULL_EPOCHS} full epochs)...")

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
    n_clusters=10,  # placeholder, we'll sweep k below
)

# Warmup: sigma frozen
model.models[0].sigma.requires_grad_(False)
model.models[0].fit(train_ds, batch_size=BATCH_SIZE, epochs=WARMUP_EPOCHS)
print(f"Warmup MSE: {model.models[0].history['mse'][-1]:.4f}")

# Full: sigma learning
model.models[0].sigma.requires_grad_(True)
model.models[0].fit(train_ds, batch_size=BATCH_SIZE, epochs=FULL_EPOCHS)
print(f"Encoder final MSE: {model.models[0].history['mse'][-1]:.4f}")

# ── Extract embeddings ONCE -- reused for all k values ───────────────────────
print("\nExtracting temporal embeddings...")
all_embeddings, _ = model.get_cluster_assignments(
    all_ds, batch_size=BATCH_SIZE)
emb_np = all_embeddings.numpy()
print(f"Embedding shape: {emb_np.shape}")
print(f"Embedding range: [{emb_np.min():.4f}, {emb_np.max():.4f}]")

# Save embeddings so we don't need to retrain if we re-run this script
np.save(os.path.join(OUT_DIR, "embeddings.npy"), emb_np)
print("Embeddings saved.")

# ── Sweep k from K_MIN to K_MAX ───────────────────────────────────────────────
print(f"\nRunning k-means for k = {K_MIN} to {K_MAX}...")

k_values = list(range(K_MIN, K_MAX + 1))
silhouettes = []
inertias = []
entropies = []

for k in k_values:
    km = KMeans(
        n_clusters=k,
        n_init=N_INIT,
        random_state=SEED,
        max_iter=300,
    )
    labels = km.fit_predict(emb_np)

    # Silhouette score -- sample for speed on large datasets
    # sklearn docs recommend sample_size for datasets > 10000
    sil = silhouette_score(
        emb_np, labels,
        sample_size=min(5000, len(emb_np)),
        random_state=SEED
    )

    # Inertia (WCSS) -- already computed by KMeans
    inertia = km.inertia_

    # Normalized entropy
    unique, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    from scipy.stats import entropy as scipy_entropy
    ent = scipy_entropy(probs) / np.log(k)  # normalized

    silhouettes.append(sil)
    inertias.append(inertia)
    entropies.append(ent)

    print(f"  k={k:2d}: silhouette={sil:.4f}, inertia={inertia:.1f}, "
          f"entropy={ent:.4f}, clusters_used={len(unique)}/{k}")

# Save results
results = np.column_stack([k_values, silhouettes, inertias, entropies])
np.save(os.path.join(OUT_DIR, "cluster_sweep_results.npy"), results)

with open(os.path.join(OUT_DIR, "cluster_sweep_results.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["k", "silhouette", "inertia", "normalized_entropy"])
    for row in results:
        writer.writerow([int(row[0]), float(row[1]),
                        float(row[2]), float(row[3])])
print("\nResults saved to CSV.")

# ── Plot 1: Silhouette score vs k ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(k_values, silhouettes, "o-",
        color="steelblue", linewidth=2, markersize=7)
ax.axvline(x=10, color="red", linestyle="--", alpha=0.7, label="k=10 (chosen)")
ax.axhline(y=max(silhouettes), color="gray", linestyle=":", alpha=0.5,
           label=f"peak={max(silhouettes):.3f} at k={k_values[silhouettes.index(max(silhouettes))]}")
ax.set_xlabel("Number of clusters (k)")
ax.set_ylabel("Silhouette score")
ax.set_title("Silhouette score vs. number of clusters — RTDBN embeddings\n"
             "myoArmReachFixed-v0, 100 episodes")
ax.set_xticks(k_values)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "silhouette_vs_k.png"), dpi=120)
plt.close()
print("Saved: silhouette_vs_k.png")

# ── Plot 2: Elbow method (inertia vs k) ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(k_values, inertias, "o-", color="darkorange", linewidth=2, markersize=7)
ax.axvline(x=10, color="red", linestyle="--", alpha=0.7, label="k=10 (chosen)")
ax.set_xlabel("Number of clusters (k)")
ax.set_ylabel("Inertia (within-cluster sum of squares)")
ax.set_title("Elbow method — RTDBN embeddings\n"
             "myoArmReachFixed-v0, 100 episodes")
ax.set_xticks(k_values)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "elbow_vs_k.png"), dpi=120)
plt.close()
print("Saved: elbow_vs_k.png")

# ── Plot 3: Combined (silhouette + inertia on dual y-axis) ───────────────────
fig, ax1 = plt.subplots(figsize=(12, 5))
ax2 = ax1.twinx()

l1, = ax1.plot(k_values, silhouettes, "o-", color="steelblue",
               linewidth=2, markersize=7, label="Silhouette score")
l2, = ax2.plot(k_values, inertias, "s--", color="darkorange",
               linewidth=2, markersize=7, label="Inertia (WCSS)")

ax1.axvline(x=10, color="red", linestyle=":", alpha=0.7, label="k=10 (chosen)")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Silhouette score", color="steelblue")
ax2.set_ylabel("Inertia (WCSS)", color="darkorange")
ax1.set_xticks(k_values)
ax1.tick_params(axis="y", labelcolor="steelblue")
ax2.tick_params(axis="y", labelcolor="darkorange")

lines = [l1, l2]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc="upper right")
ax1.set_title("Cluster quality vs. number of clusters — RTDBN embeddings\n"
              "Silhouette score (higher = better) and Inertia/WCSS (lower = better)")
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "combined_cluster_analysis.png"), dpi=120)
plt.close()
print("Saved: combined_cluster_analysis.png")

# ── Summary ───────────────────────────────────────────────────────────────────
best_k_sil = k_values[silhouettes.index(max(silhouettes))]
print(f"\n{'='*55}")
print(f"Cluster analysis complete.")
print(f"  k range tested:     {K_MIN} to {K_MAX}")
print(f"  Best silhouette:    {max(silhouettes):.4f} at k={best_k_sil}")
print(f"  Silhouette at k=10: {silhouettes[k_values.index(10)]:.4f}")
print(f"  Inertia at k=10:    {inertias[k_values.index(10)]:.1f}")
print(f"  Plots saved to:     {OUT_DIR}/")
print(f"{'='*55}")
