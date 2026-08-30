"""Shared data loading for walk_1000 model-comparison scripts: scales and windows per-trial to avoid cross-episode boundary leakage."""
import glob
import os

import numpy as np
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset


def window_single_trial(data, targets, seq_len):
    n_timesteps, n_features = data.shape
    n_sequences = n_timesteps - seq_len + 1
    sequences = np.zeros((n_sequences, seq_len, n_features), dtype=np.float32)
    seq_targets = []
    for i in range(n_sequences):
        sequences[i] = data[i:i + seq_len]
        seq_targets.append(targets[i + seq_len - 1])
    return sequences, np.array(seq_targets)


def load_and_scale_boundary_safe(files, scaler, seq_len, do_shuffle):
    all_sequences, all_targets = [], []
    n_skipped = 0
    for trial_idx, fpath in enumerate(files):
        trial_data = np.load(fpath).astype(np.float32)
        if trial_data.shape[0] < seq_len:
            n_skipped += 1
            continue
        if scaler is not None:
            trial_data = scaler.transform(trial_data)
        trial_targets = np.array([(trial_idx, t) for t in range(trial_data.shape[0])])
        sequences, seq_targets = window_single_trial(trial_data, trial_targets, seq_len)
        all_sequences.append(sequences)
        all_targets.append(seq_targets)

    sequences = np.concatenate(all_sequences, axis=0)
    seq_targets = np.concatenate(all_targets, axis=0)

    if do_shuffle:
        order = np.random.permutation(len(sequences))
        sequences = sequences[order]
        seq_targets = seq_targets[order]

    ds = SFTemporalDataset()
    ds.data_full = sequences
    ds.targets_full = seq_targets
    ds.transform = None
    ds.seq_len = seq_len
    return ds, n_skipped


def split_walk_files(data_dir, seq_len, val_percent=0.15, test_percent=0.15, seed=42):
    """Percentage split (70/15/15, matching the PLOS-scale reach config) over episodes long enough to form at least one window."""
    all_files = sorted(glob.glob(os.path.join(data_dir, "episode_*.npy")))
    all_files = [f for f in all_files if "_gait" not in os.path.basename(f)]
    eligible = [f for f in all_files if np.load(f).shape[0] >= seq_len]

    np.random.seed(seed)
    indices = np.random.permutation(len(eligible))
    n_test = int(len(eligible) * test_percent)
    n_val = int(len(eligible) * val_percent)
    n_train = len(eligible) - n_val - n_test

    train_files = [eligible[i] for i in indices[:n_train]]
    val_files = [eligible[i] for i in indices[n_train:n_train + n_val]]
    test_files = [eligible[i] for i in indices[n_train + n_val:]]
    return train_files, val_files, test_files, len(all_files)
