"""Regenerates Fig 1 for the paper."""
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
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


def load_ds(files, seq_len):
    all_data, all_targets = [], []
    for i, fpath in enumerate(files):
        ep = scaler.transform(np.load(fpath).astype(np.float32))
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
m3.fit(train_ds, batch_size=BATCH_SIZE, epochs=WARMUP_EPOCHS)
m3.sigma.requires_grad_(True)
m3.fit(train_ds, batch_size=BATCH_SIZE, epochs=FULL_EPOCHS)
variance_history = m3.history["mse"].copy()
print(f"  Final MSE: {variance_history[-1]:.2f}")

# Plot: all three on one figure
fig, ax = plt.subplots(figsize=(8, 4))

epochs_x = range(1, EPOCHS + 1)
ax.plot(epochs_x, bernoulli_history, color="#2166ac",
        linewidth=2, label="Bernoulli RTRBM")
ax.plot(epochs_x, gaussian_history,  color="#d6604d",
        linewidth=2, label="Gaussian RTRBM (fixed variance)")
ax.plot(epochs_x, variance_history,  color="#1a9641",
        linewidth=2, label="RTVarianceGaussianRBM (learned variance)")
ax.axvline(x=WARMUP_EPOCHS, color="gray", linestyle="--",
           alpha=0.6, linewidth=1, label=r"$\boldsymbol{\sigma}$ unfrozen (epoch 15)")

ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Reconstruction MSE", fontsize=11)
ax.set_title("Training MSE — three RTRBM variants\n"
             r"myoArmReachFixed-v0, $n_h=64$, $T=20$", fontsize=11)
ax.legend(fontsize=9, loc="upper right")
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
