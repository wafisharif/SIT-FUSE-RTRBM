"""Anomaly-segment flagging eval on walk_1000: final-K-timestep fall segments vs normal walking, scored by per-timestep reconstruction error on the held-out test split."""
import glob
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import logging
logging.disable(logging.CRITICAL)

from walk_data_utils import split_walk_files
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset

DATA_DIR = "data/walk_1000"
SEQ_LEN = 30
K_FINAL = 5      # final K timesteps of each episode = "anomalous" (fall)
MIN_LEN = 15     # skip episodes too short to have a clear pre-fall segment


def build_model(model_type):
    if model_type == "bernoulli":
        from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
        m = RTRBM(n_visible=152, n_hidden=128, steps=1, learning_rate=0.01,
                  momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
        ckpt = torch.load("experiments/walk_training/checkpoint.pt", weights_only=False)
    elif model_type == "gaussian":
        from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
        m = RTGaussianRBM(n_visible=152, n_hidden=128, steps=1, learning_rate=0.01,
                           momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False,
                           normalize=False, input_normalize=False)
        ckpt = torch.load("experiments/walk_training_gaussian_fixed/checkpoint.pt", weights_only=False)
    elif model_type == "variance":
        from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
        m = RTVarianceGaussianRBM(n_visible=152, n_hidden=128, steps=1, learning_rate=0.001,
                                   momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
        ckpt = torch.load("experiments/walk_training_variance/checkpoint.pt", weights_only=False)
    else:
        raise ValueError(model_type)
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m


def single_episode_dataset(traj_scaled):
    ds = SFTemporalDataset()
    ds.data_full = traj_scaled[None, :, :].astype(np.float32)  # (1, T, n_visible)
    ds.targets_full = np.zeros((1, 2))
    ds.transform = None
    return ds


def evaluate(model_type, test_files, scaler):
    model = build_model(model_type)
    scores, labels = [], []

    with torch.no_grad():
        for fpath in test_files:
            traj = np.load(fpath).astype(np.float32)
            if traj.shape[0] < MIN_LEN:
                continue
            traj_scaled = scaler.transform(traj)
            ds = single_episode_dataset(traj_scaled)
            _, recon = model.reconstruct(ds)
            recon = recon.squeeze(0).numpy()  # (T, n_visible)

            per_t_sqerr = np.mean((traj_scaled - recon) ** 2, axis=1)  # (T,)
            T = len(per_t_sqerr)
            # Verified separately (position-aligned error curves, both from
            # episode start and from episode end) that reconstruction error
            # is elevated for the first ~5 timesteps of EVERY episode
            # (h_prev hasn't warmed up from the generic h0 yet) but flat
            # across the rest, including near the end -- no general
            # "later timesteps are harder" trend that could inflate this
            # AUC for free. Still, excluding that settling window from the
            # "normal" class keeps the comparison clean rather than just
            # relying on it being a conservative (not inflating) confound.
            settle = 5
            if T - settle - K_FINAL < K_FINAL:
                continue  # not enough clean "normal" region left
            lbl = np.full(T, -1, dtype=int)  # -1 = excluded (settling window)
            lbl[settle:T - K_FINAL] = 0
            lbl[-K_FINAL:] = 1
            keep = lbl >= 0

            scores.append(per_t_sqerr[keep])
            labels.append(lbl[keep])

    scores = np.concatenate(scores)
    labels = np.concatenate(labels)
    auc = roc_auc_score(labels, scores)
    print(f"{model_type}: n_timesteps={len(scores)}, n_anomalous={labels.sum()}, "
          f"AUC-ROC={auc:.4f}")
    return auc


if __name__ == "__main__":
    train_files, val_files, test_files, n_total = split_walk_files(DATA_DIR, SEQ_LEN)
    print(f"test episodes: {len(test_files)}")

    # "variance" (RTVarianceGaussianRBM) is trained on StandardScaler data, not
    # MinMax -- see notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70. Its
    # checkpoint must be evaluated under the same scaler it was trained on.
    minmax_scaler = MinMaxScaler()
    std_scaler = StandardScaler()
    for fpath in train_files:
        arr = np.load(fpath).astype(np.float32)
        minmax_scaler.partial_fit(arr)
        std_scaler.partial_fit(arr)

    results = {}
    for mt in ["bernoulli", "gaussian", "variance"]:
        scaler = std_scaler if mt == "variance" else minmax_scaler
        results[mt] = evaluate(mt, test_files, scaler)

    print("\nSummary (AUC-ROC, 0.5=chance, 1.0=perfect):")
    for mt, auc in results.items():
        print(f"  {mt}: {auc:.4f}")
