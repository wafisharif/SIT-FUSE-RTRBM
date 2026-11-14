"""Regenerates Fig 1 for the paper."""
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
RTVarianceGaussianRBM.negative_particle = "sample"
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


# Rerun on the pinned, momentum-biased-policy dataset (myosuite==2.12.2,
# gymnasium==1.2.3, 80-dim observation) -- the old reach_fixed data this
# script originally pointed at is the pre-pin, 78-dim, pure-random-policy
# dataset and is stale relative to every other PLOS-track/TMLR-migration
# result (same reasoning as ablation_rtdbn.py's DATA_DIR comment).
DATA_DIR = "data/reach_fixed_biased_100"
OUT_DIR = "experiments/signfix_rerun/fig1_B"  # new dir, does not overwrite the old (stale-data) paper_figures/ artifacts
SEQ_LEN = 20
N_VISIBLE = 80
N_HIDDEN = 64
BATCH_SIZE = 32
WARMUP_EPOCHS = 15
FULL_EPOCHS = 15
EPOCHS = 30
LR = 0.001
SEED = 42
os.makedirs(OUT_DIR, exist_ok=True)
RESULT_PATH = os.path.join(OUT_DIR, "result.json")

if os.path.exists(RESULT_PATH):
    import json
    import sys
    with open(RESULT_PATH) as f:
        print("[already complete]")
        print(json.dumps(json.load(f), indent=2))
    sys.exit(0)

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


def _window_single_trial(data, targets, seq_len):
    # Windows within one episode only -- never spans two episodes, unlike
    # init_from_array on a concatenated array (same fix as ablation_rtdbn.py
    # and the Sept 6 boundary-windowing fix applied to cluster_analysis.py /
    # train_reach_rtdbn.py / test_evaluation.py).
    n_timesteps, n_features = data.shape
    n_sequences = n_timesteps - seq_len + 1
    sequences = np.zeros((n_sequences, seq_len, n_features), dtype=np.float32)
    seq_targets = []
    for i in range(n_sequences):
        sequences[i] = data[i:i + seq_len]
        seq_targets.append(targets[i + seq_len - 1])
    return sequences, np.array(seq_targets)


def load_ds(files, seq_len, use_scaler):
    all_sequences, all_seq_targets = [], []
    for i, fpath in enumerate(files):
        ep = use_scaler.transform(np.load(fpath).astype(np.float32))
        targets = np.array([(i, t) for t in range(len(ep))])
        seqs, seq_targets = _window_single_trial(ep, targets, seq_len)
        all_sequences.append(seqs)
        all_seq_targets.append(seq_targets)
    sequences = np.concatenate(all_sequences, axis=0)
    seq_targets = np.concatenate(all_seq_targets, axis=0)
    order = np.random.permutation(len(sequences))
    sequences = sequences[order]
    seq_targets = seq_targets[order]
    ds = SFTemporalDataset()
    ds.data_full = sequences
    ds.targets_full = seq_targets
    ds.seq_len = seq_len
    ds.transform = None
    return ds


train_ds = load_ds(train_files, SEQ_LEN, use_scaler=scaler)
train_ds_std = load_ds(train_files, SEQ_LEN, use_scaler=std_scaler)
print(f"Train sequences: {len(train_ds)}")

# ---- Checkpointed per EPOCH, resumable across sandbox wall-clock limits ----
# Each model object (including its internal SGD optimizer state, since
# Model.optimizer is a plain attribute pickled along with everything else) is
# saved to its own file after every single epoch, so a run that gets killed
# by the sandbox's ~163-178s wall-clock cap loses at most one epoch of work,
# never a whole model's training.
import time
START = time.time()
TIME_BUDGET_S = 150  # leave headroom under the sandbox's hard cap for save + exit

MODEL_PATH = os.path.join(OUT_DIR, "_model_{name}.pt")
HIST_PATH = os.path.join(OUT_DIR, "_history_{name}.json")


def train_checkpointed(name, model_ctor, ds, total_epochs, sigma_unfreeze_at=None):
    """Trains one model in 1-epoch increments, checkpointing after every
    epoch. Safe to call repeatedly across separate process invocations --
    picks up exactly where the last call left off."""
    import json
    mpath = MODEL_PATH.format(name=name)
    hpath = HIST_PATH.format(name=name)

    if os.path.exists(hpath):
        with open(hpath) as f:
            hist = json.load(f)
        if hist["epoch"] >= total_epochs:
            print(f"[skip] {name} already complete at epoch {hist['epoch']}/{total_epochs}, "
                  f"final MSE {hist['mse'][-1]:.2f}")
            return hist["mse"]
        model = torch.load(mpath, map_location="cpu", weights_only=False)
        start_epoch = hist["epoch"]
        print(f"[resume] {name} at epoch {start_epoch}/{total_epochs}, "
              f"last MSE {hist['mse'][-1]:.2f}")
    else:
        torch.manual_seed(SEED)
        model = model_ctor()
        hist = {"epoch": 0, "mse": []}
        start_epoch = 0
        print(f"[start] {name}")

    for epoch in range(start_epoch, total_epochs):
        if sigma_unfreeze_at is not None:
            model.sigma.requires_grad_(epoch >= sigma_unfreeze_at)
        model.fit(ds, batch_size=BATCH_SIZE, epochs=1)
        hist["epoch"] = epoch + 1
        hist["mse"].append(float(model.history["mse"][-1]))
        torch.save(model, mpath)
        with open(hpath, "w") as f:
            json.dump(hist, f)
        elapsed = time.time() - START
        if elapsed > TIME_BUDGET_S and epoch + 1 < total_epochs:
            print(f"  [checkpoint] {name} epoch {epoch+1}/{total_epochs} "
                  f"(MSE {hist['mse'][-1]:.2f}), stopping for time budget "
                  f"({elapsed:.0f}s elapsed)")
            return None  # signal: not done yet, caller should stop
    print(f"  {name} complete: final MSE {hist['mse'][-1]:.2f}")
    return hist["mse"]


bernoulli_history = train_checkpointed(
    "bernoulli",
    lambda: RTRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1,
                  learning_rate=LR, use_gpu=False),
    train_ds, EPOCHS)
if bernoulli_history is None:
    import sys
    print("\n[stopping this run -- rerun the script to continue]")
    sys.exit(0)

gaussian_history = train_checkpointed(
    "gaussian",
    lambda: RTGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1,
                          learning_rate=LR, use_gpu=False,
                          normalize=True, input_normalize=False),
    train_ds, EPOCHS)
if gaussian_history is None:
    import sys
    print("\n[stopping this run -- rerun the script to continue]")
    sys.exit(0)

variance_history = train_checkpointed(
    "variance",
    lambda: RTVarianceGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN,
                                  steps=1, learning_rate=LR, use_gpu=False),
    train_ds_std, EPOCHS, sigma_unfreeze_at=WARMUP_EPOCHS)
if variance_history is None:
    import sys
    print("\n[stopping this run -- rerun the script to continue]")
    sys.exit(0)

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

import json
result = {
    "data_dir": DATA_DIR,
    "n_visible": N_VISIBLE,
    "n_train_sequences": len(train_ds),
    "bernoulli_first_mse": float(bernoulli_history[0]),
    "bernoulli_final_mse": float(bernoulli_history[-1]),
    "gaussian_first_mse": float(gaussian_history[0]),
    "gaussian_final_mse": float(gaussian_history[-1]),
    "variance_first_mse": float(variance_history[0]),
    "variance_final_mse": float(variance_history[-1]),
}
with open(RESULT_PATH, "w") as f:
    json.dump(result, f, indent=2)
print(f"Saved: {RESULT_PATH}")
print(json.dumps(result, indent=2))
