"""Regenerates Fig 1 for the paper."""
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import matplotlib.pyplot as plt
import matplotlib
import torch
import numpy as np
import glob
import os
import logging
logging.disable(logging.CRITICAL)

matplotlib.use("Agg")


DATA_DIR = "data/reach_fixed"
OUT_DIR = "experiments/paper_figures"
SEQ_LEN = 20
N_VISIBLE = 78
N_HIDDEN = 64
BATCH_SIZE = 32
WARMUP_EPOCHS = 15
FULL_EPOCHS = 15
EPOCHS = 30
LR = 0.001
SEED = 42
os.makedirs(OUT_DIR, exist_ok=True)

# Data
all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
np.random.seed(SEED)
torch.manual_seed(SEED)
indices = np.random.permutation(len(all_files))
train_files = [all_files[i] for i in indices[:70]]

scaler = MinMaxScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))

# RTVarianceGaussianRBM gets its own StandardScaler-fit data: MinMax-to-[0,1]
# left its learned per-feature sigma converging to a near-uniform ~0.9 for
# every channel, which tanked R^2 despite a good-looking MSE (see
# notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70). Confirmed at this exact
# config: median R^2 went from -0.037 to 0.211. Bernoulli and fixed-variance
# Gaussian keep MinMax -- only the variance model was tested against this fix.
std_scaler = StandardScaler()
for fpath in train_files:
    std_scaler.partial_fit(np.load(fpath).astype(np.float32))


def load_ds(files, seq_len, use_scaler=scaler):
    all_data, all_targets = [], []
    for i, fpath in enumerate(files):
        ep = use_scaler.transform(np.load(fpath).astype(np.float32))
        targets = np.array([(i, t) for t in range(len(ep))])
        all_data.append(ep)
        all_targets.append(targets)
    ds = SFTemporalDataset()
    ds.init_from_array(
        np.concatenate(all_data), np.concatenate(all_targets),
        seq_len=seq_len, do_shuffle=True
    )
    return ds


train_ds = load_ds(train_files, SEQ_LEN)
train_ds_std = load_ds(train_files, SEQ_LEN, use_scaler=std_scaler)
print(f"Train sequences: {len(train_ds)}")

# Model 1: Bernoulli RTRBM
print("\nTraining Bernoulli RTRBM...")
torch.manual_seed(SEED)
m1 = RTRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN,
           steps=1, learning_rate=LR, use_gpu=False)
m1.fit(train_ds, batch_size=BATCH_SIZE, epochs=EPOCHS)
bernoulli_history = m1.history["mse"].copy()
print(f"  Final MSE: {bernoulli_history[-1]:.2f}")

# Model 2: Gaussian RTRBM
print("\nTraining Gaussian RTRBM (fixed variance)...")
torch.manual_seed(SEED)
m2 = RTGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN,
                   steps=1, learning_rate=LR, use_gpu=False,
                   normalize=True, input_normalize=False)
m2.fit(train_ds, batch_size=BATCH_SIZE, epochs=EPOCHS)
gaussian_history = m2.history["mse"].copy()
print(f"  Final MSE: {gaussian_history[-1]:.2f}")

# Model 3: VarianceGaussian RTRBM
print("\nTraining RTVarianceGaussianRBM (learned variance)...")
torch.manual_seed(SEED)
m3 = RTVarianceGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN,
                           steps=1, learning_rate=LR, use_gpu=False)
m3.sigma.requires_grad_(False)
m3.fit(train_ds_std, batch_size=BATCH_SIZE, epochs=WARMUP_EPOCHS)
m3.sigma.requires_grad_(True)
m3.fit(train_ds_std, batch_size=BATCH_SIZE, epochs=FULL_EPOCHS)
variance_history = m3.history["mse"].copy()
print(f"  Final MSE: {variance_history[-1]:.2f}")

# Plot: all three on one figure
# NOTE: RTVarianceGaussianRBM (m3) now trains on StandardScaler-scaled data
# (zero-mean/unit-variance) while Bernoulli (m1) and fixed-variance Gaussian
# (m2) still train on MinMaxScaler [0,1] data (see std_scaler block above and
# notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70). Raw MSE is no longer on a
# shared scale across all three models, so RTVarianceGaussianRBM gets its own
# right-hand axis instead of being plotted against the same axis as the other
# two -- otherwise its now much larger MSE (unbounded/standardized target
# range) would visually read as "got worse," when it is in fact reconstructing
# the data far better in real terms (val R^2 improved from -0.037 to 0.211 at
# this exact config). Bernoulli and fixed-variance Gaussian remain on a shared
# left axis since both are still MinMax-scaled and genuinely comparable to
# each other.
fig, ax = plt.subplots(figsize=(8, 4))
ax2 = ax.twinx()

epochs_x = range(1, EPOCHS + 1)
l1, = ax.plot(epochs_x, bernoulli_history, color="#2166ac",
              linewidth=2, label="Bernoulli RTRBM")
l2, = ax.plot(epochs_x, gaussian_history,  color="#d6604d",
              linewidth=2, label="Gaussian RTRBM (fixed variance)")
l3, = ax2.plot(epochs_x, variance_history,  color="#1a9641", linestyle="--",
               linewidth=2, label="RTVarianceGaussianRBM (learned variance, right axis)")
vline = ax.axvline(x=WARMUP_EPOCHS, color="gray", linestyle=":",
                    alpha=0.6, linewidth=1, label=r"$\boldsymbol{\sigma}$ unfrozen (epoch 15)")

ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Reconstruction MSE (MinMax [0,1] scale)", fontsize=11, color="#2166ac")
ax2.set_ylabel("Reconstruction MSE (StandardScaler scale)", fontsize=11, color="#1a9641")
ax.tick_params(axis="y", labelcolor="#2166ac")
ax2.tick_params(axis="y", labelcolor="#1a9641")
ax.set_title("Training MSE — three RTRBM variants\n"
             r"myoArmReachFixed-v0, $n_h=64$, $T=20$"
             "\n(note: RTVarianceGaussianRBM uses a different input scale — see right axis)",
             fontsize=10)
lines = [l1, l2, l3, vline]
labels = [l.get_label() for l in lines]
ax.legend(lines, labels, fontsize=8, loc="upper right")
ax.grid(True, alpha=0.3)
ax.set_xlim(1, EPOCHS)

plt.tight_layout()
fpath = os.path.join(OUT_DIR, "fig1_training_mse_comparison.png")
plt.savefig(fpath, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {fpath}")
print(f"\nFinal MSEs: Bernoulli={bernoulli_history[-1]:.2f}, "
      f"Gaussian={gaussian_history[-1]:.2f}, "
      f"VarianceGaussian={variance_history[-1]:.2f}")
