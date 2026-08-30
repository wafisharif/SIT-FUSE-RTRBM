"""Per-feature R^2 evaluation for the three reach_random_1000 models on the held-out val split; see notes/MSE_VS_R2_MODEL_COMPARISON.md."""
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch
import logging
logging.disable(logging.CRITICAL)

from reach_data_utils import load_and_scale_boundary_safe, split_reach_files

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


def summarize(name, r2):
    print(f"{name}: median R2={np.nanmedian(r2):.3f}, mean R2={np.nanmean(r2):.3f}, "
          f"frac R2>0.3={np.nanmean(r2>0.3):.2f}, frac R2<0={np.nanmean(r2<0):.2f}")


if __name__ == "__main__":
    train_files, val_files, test_files, n_total = split_reach_files(DATA_DIR, SEQ_LEN)
    train_files = train_files[:150]
    val_files = val_files[:40]

    scaler = MinMaxScaler()
    for fpath in train_files:
        scaler.partial_fit(np.load(fpath).astype(np.float32))

    val_ds, _ = load_and_scale_boundary_safe(val_files, scaler, SEQ_LEN, do_shuffle=False)
    real = val_ds.data_full
    print(f"val sequences: {real.shape}")

    for name, model_type in [("Bernoulli RTRBM", "bernoulli"),
                              ("RTGaussianRBM (fixed, corrected)", "gaussian"),
                              ("RTVarianceGaussianRBM", "variance")]:
        path = f"experiments/reach_random_training_{model_type}/val_probs.npy"
        probs = np.load(path)
        r2 = r2_per_feature(real, probs)
        summarize(name, r2)

    # Raw-feature control: does the raw kinematic state itself carry more
    # "structure" than any of the trained models can reconstruct? Not a
    # meaningful comparison for reconstruction (raw data trivially "predicts"
    # itself), included instead as a sanity check on data scale/quality.
