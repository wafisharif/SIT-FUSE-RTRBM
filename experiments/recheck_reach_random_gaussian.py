"""Rechecks reach_random_1000's RTGaussianRBM R^2 post reconstruct()-bug fix, to isolate how much of the prior -3.272 median R^2 was the bug."""
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
import logging
logging.disable(logging.CRITICAL)

import sys
sys.path.insert(0, "experiments")
from reach_data_utils import load_and_scale_boundary_safe, split_reach_files
from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM

DATA_DIR = "data/reach_random_1000"
SEQ_LEN = 20
N_VISIBLE = 80
N_HIDDEN = 64


def r2_per_feature(real, pred):
    r2s = []
    for f in range(real.shape[2]):
        y = real[:, :, f].ravel()
        yhat = pred[:, :, f].ravel()
        ss_res = np.sum((y - yhat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2s.append(1 - ss_res / ss_tot if ss_tot > 1e-8 else float("nan"))
    return np.array(r2s)


train_files, val_files, test_files, n_total = split_reach_files(DATA_DIR, SEQ_LEN)
train_files = train_files[:150]
val_files = val_files[:40]

scaler = MinMaxScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))

val_ds, _ = load_and_scale_boundary_safe(val_files, scaler, SEQ_LEN, do_shuffle=False)
real = val_ds.data_full
print(f"val sequences: {real.shape}")

model = RTGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=0.001,
                       momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False,
                       normalize=False, input_normalize=False)
ckpt = torch.load("experiments/reach_random_training_gaussian/checkpoint.pt", weights_only=False)
model.load_state_dict(ckpt["model_state"])
print(f"Loaded checkpoint: {ckpt['epochs_done']} epochs done, final train MSE={ckpt['history'][-1]:.4f}")

# OLD (buggy) saved val_probs, for direct before/after comparison
old_probs = np.load("experiments/reach_random_training_gaussian/val_probs.npy")
old_r2 = r2_per_feature(real, old_probs)
print(f"\nOLD (buggy reconstruct(), pre-existing val_probs.npy):")
print(f"  median R2={np.nanmedian(old_r2):.4f}, mean R2={np.nanmean(old_r2):.4f}, "
      f"frac R2<0={np.nanmean(old_r2<0):.3f}")

# NEW (fixed) reconstruct() on the exact same trained weights
new_mse, new_probs_t = model.reconstruct(val_ds)
new_probs = new_probs_t.detach().numpy()
new_r2 = r2_per_feature(real, new_probs)
print(f"\nNEW (fixed reconstruct(), same checkpoint/weights, same val split):")
print(f"  val MSE={new_mse.item():.4f}")
print(f"  median R2={np.nanmedian(new_r2):.4f}, mean R2={np.nanmean(new_r2):.4f}, "
      f"frac R2<0={np.nanmean(new_r2<0):.3f}")

np.save("experiments/reach_random_training_gaussian/val_probs_fixed.npy", new_probs)
print("\nSaved corrected reconstruction to val_probs_fixed.npy (old val_probs.npy left untouched for the record).")
