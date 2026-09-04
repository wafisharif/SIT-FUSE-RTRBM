"""Anomaly-segment flagging eval on reach_random_1000: short (unreachable-target) vs full episodes, scored by un-windowed reconstruction error; see notes/REACH_RANDOM_DATA_GENERATION.md."""
import glob
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import logging
logging.disable(logging.CRITICAL)

from reach_data_utils import split_reach_files
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset

DATA_DIR = "data/reach_random_1000"
SEQ_LEN = 20


def build_model(model_type):
    if model_type == "bernoulli":
        from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
        m = RTRBM(n_visible=80, n_hidden=64, steps=1, learning_rate=0.001,
                  momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
    elif model_type == "gaussian":
        from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
        m = RTGaussianRBM(n_visible=80, n_hidden=64, steps=1, learning_rate=0.001,
                           momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False,
                           normalize=False, input_normalize=False)
    elif model_type == "variance":
        from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
        m = RTVarianceGaussianRBM(n_visible=80, n_hidden=64, steps=1, learning_rate=0.001,
                                   momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
    else:
        raise ValueError(model_type)
    ckpt = torch.load(f"experiments/reach_random_training_{model_type}/checkpoint.pt", weights_only=False)
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m


def single_episode_dataset(traj_scaled):
    ds = SFTemporalDataset()
    ds.data_full = traj_scaled[None, :, :].astype(np.float32)
    ds.targets_full = np.zeros((1, 2))
    ds.transform = None
    return ds


def evaluate(model_type, anomalous_files, normal_files, scaler):
    model = build_model(model_type)
    scores, labels = [], []

    # IMPORTANT: score both classes over the SAME number of timesteps (the
    # first 3). Initial verification (not shown here, see
    # notes/ANOMALY_DETECTION_EVAL.md) found that comparing anomalous
    # 3-step episodes against normal episodes' FULL 151-step mean gives a
    # trivial, artifactual AUC=1.0 -- reconstruction error is high for the
    # first few timesteps of literally every episode (h_prev starts at the
    # generic h0, not yet conditioned on this trajectory), and a 151-step
    # mean is diluted by ~148 later, easier timesteps that have nothing to
    # do with whether the episode was anomalous. Truncating every episode
    # to its first 3 timesteps controls for that and tests the real
    # question: given the same short window, does reconstruction error
    # still separate anomalous from normal episodes?
    with torch.no_grad():
        for fpath, lbl in [(f, 1) for f in anomalous_files] + [(f, 0) for f in normal_files]:
            traj = np.load(fpath).astype(np.float32)[:3]
            traj_scaled = scaler.transform(traj)
            ds = single_episode_dataset(traj_scaled)
            _, recon = model.reconstruct(ds)
            recon = recon.squeeze(0).numpy()
            score = np.mean((traj_scaled - recon) ** 2)
            scores.append(score)
            labels.append(lbl)

    scores = np.array(scores)
    labels = np.array(labels)
    auc = roc_auc_score(labels, scores)
    print(f"{model_type}: n_anomalous={labels.sum()}, n_normal={(labels==0).sum()}, AUC-ROC={auc:.4f}")
    return auc


if __name__ == "__main__":
    all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
    lens = {f: np.load(f).shape[0] for f in all_files}

    # Exclude the 150/40 files used for training/R^2 eval to keep this
    # independent (those files are the first N in the seeded permutation
    # split_reach_files produces -- excluding the first 150+40=190 by that
    # same split, restricted to length>=20).
    train_files, val_files, _, _ = split_reach_files(DATA_DIR, SEQ_LEN)
    used = set(train_files[:150]) | set(val_files[:40])

    anomalous_files = [f for f in all_files if lens[f] == 3]
    normal_files = [f for f in all_files if lens[f] == 151 and f not in used]
    print(f"anomalous (3-step): {len(anomalous_files)}, normal (151-step, held out): {len(normal_files)}")

    # Match train_reach_random.py's per-model scaler convention: "variance"
    # (RTVarianceGaussianRBM) was trained on StandardScaler data, not MinMax
    # (see notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70), so its checkpoint
    # must be evaluated under the same scaler it was trained on.
    minmax_scaler = MinMaxScaler()
    std_scaler = StandardScaler()
    for fpath in train_files[:150]:
        arr = np.load(fpath).astype(np.float32)
        minmax_scaler.partial_fit(arr)
        std_scaler.partial_fit(arr)

    results = {}
    for mt in ["bernoulli", "gaussian", "variance"]:
        scaler = std_scaler if mt == "variance" else minmax_scaler
        results[mt] = evaluate(mt, anomalous_files, normal_files, scaler)

    print("\nSummary (AUC-ROC, 0.5=chance, 1.0=perfect):")
    for mt, auc in results.items():
        print(f"  {mt}: {auc:.4f}")
