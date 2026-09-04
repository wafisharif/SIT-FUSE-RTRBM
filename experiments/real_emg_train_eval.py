"""Small-scale real-data sim-to-real check: 3-subject PhysioNet EMG (Katmah et al. 2026, doi.org/10.13026/r0ea-7161) vs. simulated walk_1000; directional check only, not a high-powered replication."""
import glob
import os

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import logging
logging.disable(logging.CRITICAL)

import sys
sys.path.insert(0, "experiments")
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset

DATA_DIR = "data/real_emg_walk"
SEQ_LEN = 8
N_VISIBLE = 12
N_HIDDEN = 8
BATCH_SIZE = 8
EPOCHS = 30


def window_single_trial(data, targets, seq_len):
    n_timesteps, n_features = data.shape
    n_sequences = n_timesteps - seq_len + 1
    sequences = np.zeros((n_sequences, seq_len, n_features), dtype=np.float32)
    seq_targets = []
    for i in range(n_sequences):
        sequences[i] = data[i:i + seq_len]
        seq_targets.append(targets[i + seq_len - 1])
    return sequences, np.array(seq_targets)


def load_and_scale(files, scaler, seq_len, do_shuffle, seed=None):
    all_sequences, all_targets = [], []
    for trial_idx, fpath in enumerate(files):
        trial_data = np.load(fpath).astype(np.float32)
        trial_data = scaler.transform(trial_data)
        trial_targets = np.array([(trial_idx, t) for t in range(trial_data.shape[0])])
        sequences, seq_targets = window_single_trial(trial_data, trial_targets, seq_len)
        all_sequences.append(sequences)
        all_targets.append(seq_targets)
    sequences = np.concatenate(all_sequences, axis=0)
    seq_targets = np.concatenate(all_targets, axis=0)
    if do_shuffle:
        rng = np.random.RandomState(seed)
        order = rng.permutation(len(sequences))
        sequences = sequences[order]
        seq_targets = seq_targets[order]
    ds = SFTemporalDataset()
    ds.data_full = sequences
    ds.targets_full = seq_targets
    ds.transform = None
    ds.seq_len = seq_len
    return ds


def get_model(model_type):
    if model_type == "bernoulli":
        from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
        return RTRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=0.01,
                     momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
    elif model_type == "gaussian":
        from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
        return RTGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=0.01,
                              momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False,
                              normalize=False, input_normalize=False)
    elif model_type == "variance":
        from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
        return RTVarianceGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=0.005,
                                      momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
    raise ValueError(model_type)


def r2_per_feature(real, pred):
    r2s = []
    for f in range(real.shape[2]):
        y = real[:, :, f].ravel()
        yhat = pred[:, :, f].ravel()
        ss_res = np.sum((y - yhat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2s.append(1 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan"))
    return np.array(r2s)


def main():
    train_files = [os.path.join(DATA_DIR, "real_emg_S2_0.5.npy"),
                   os.path.join(DATA_DIR, "real_emg_S3_0.5.npy")]
    test_files = [os.path.join(DATA_DIR, "real_emg_S4_0.5.npy")]

    # "variance" (RTVarianceGaussianRBM) needs StandardScaler, not MinMax --
    # see notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70. Bernoulli/fixed
    # Gaussian keep MinMax.
    minmax_scaler = MinMaxScaler()
    std_scaler = StandardScaler()
    for fpath in train_files:
        arr = np.load(fpath).astype(np.float32)
        minmax_scaler.partial_fit(arr)
        std_scaler.partial_fit(arr)

    train_ds_minmax = load_and_scale(train_files, minmax_scaler, SEQ_LEN, do_shuffle=True, seed=42)
    test_ds_minmax = load_and_scale(test_files, minmax_scaler, SEQ_LEN, do_shuffle=False)
    train_ds_std = load_and_scale(train_files, std_scaler, SEQ_LEN, do_shuffle=True, seed=42)
    test_ds_std = load_and_scale(test_files, std_scaler, SEQ_LEN, do_shuffle=False)
    print(f"Train sequences: {len(train_ds_minmax)}, Test sequences: {len(test_ds_minmax)}")

    results_mse = {}
    results_r2 = {}
    for model_type in ["bernoulli", "gaussian", "variance"]:
        train_ds = train_ds_std if model_type == "variance" else train_ds_minmax
        test_ds = test_ds_std if model_type == "variance" else test_ds_minmax
        real = test_ds.data_full

        model = get_model(model_type)
        if model_type == "variance":
            half = EPOCHS // 2
            model.sigma.requires_grad_(False)
            model.fit(train_ds, batch_size=BATCH_SIZE, epochs=half)
            model.sigma.requires_grad_(True)
            model.fit(train_ds, batch_size=BATCH_SIZE, epochs=EPOCHS - half)
        else:
            model.fit(train_ds, batch_size=BATCH_SIZE, epochs=EPOCHS)

        test_mse, test_probs = model.reconstruct(test_ds)
        probs = test_probs.detach().numpy()
        r2 = r2_per_feature(real, probs)
        results_mse[model_type] = float(np.mean((real - probs) ** 2))
        results_r2[model_type] = r2
        print(f"{model_type}: bounded-array test MSE={results_mse[model_type]:.5g}, "
              f"median R2={np.nanmedian(r2):.3f}, mean R2={np.nanmean(r2):.3f}, "
              f"frac R2<0={np.nanmean(r2 < 0):.2f}")
        np.save(f"experiments/real_emg_{model_type}_test_probs.npy", probs)
        np.save(f"experiments/real_emg_{model_type}_r2.npy", r2)

    print("\nSummary (bounded-array MSE, median R2):")
    for mt in ["bernoulli", "gaussian", "variance"]:
        print(f"  {mt}: MSE={results_mse[mt]:.5g}, median R2={np.nanmedian(results_r2[mt]):.3f}")


if __name__ == "__main__":
    main()
