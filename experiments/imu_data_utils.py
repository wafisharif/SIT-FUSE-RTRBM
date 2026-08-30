"""Shared loading/splitting for the full-scale real IMU sim-to-real check: subject-level split, non-overlapping windows."""
import glob
import json
import os

import numpy as np


def window_single_trial(data, targets, seq_len, stride):
    n_timesteps, n_features = data.shape
    starts = list(range(0, n_timesteps - seq_len + 1, stride))
    sequences = np.zeros((len(starts), seq_len, n_features), dtype=np.float32)
    seq_targets = []
    for i, s in enumerate(starts):
        sequences[i] = data[s:s + seq_len]
        seq_targets.append(targets[s + seq_len - 1])
    return sequences, np.array(seq_targets)


def load_and_scale_boundary_safe(files, scaler, seq_len, stride, do_shuffle, seed=42):
    all_sequences, all_targets = [], []
    for trial_idx, fpath in enumerate(files):
        trial_data = np.load(fpath).astype(np.float32)
        if trial_data.shape[0] < seq_len:
            continue
        if scaler is not None:
            trial_data = scaler.transform(trial_data)
        trial_targets = np.array([(trial_idx, t) for t in range(trial_data.shape[0])])
        sequences, seq_targets = window_single_trial(trial_data, trial_targets, seq_len, stride)
        all_sequences.append(sequences)
        all_targets.append(seq_targets)

    sequences = np.concatenate(all_sequences, axis=0)
    seq_targets = np.concatenate(all_targets, axis=0)

    if do_shuffle:
        rng = np.random.RandomState(seed)
        order = rng.permutation(len(sequences))
        sequences = sequences[order]
        seq_targets = seq_targets[order]

    from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
    ds = SFTemporalDataset()
    ds.data_full = sequences
    ds.targets_full = seq_targets
    ds.transform = None
    ds.seq_len = seq_len
    return ds


def split_imu_subjects(data_dir, val_percent=0.15, test_percent=0.15, seed=42):
    """Subject-level 70/15/15 split, matching the PLOS-scale reach config's convention (myosuite_reach_rtdbn_plos.yaml)."""
    with open(os.path.join(data_dir, "metadata.json"), "r") as f:
        meta = json.load(f)["sessions"]

    subjects = sorted(set(m["subject"] for m in meta.values()), key=lambda s: int(s[1:]))

    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(subjects))
    n_test = int(len(subjects) * test_percent)
    n_val = int(len(subjects) * val_percent)
    n_train = len(subjects) - n_val - n_test

    train_subjects = {subjects[i] for i in idx[:n_train]}
    val_subjects = {subjects[i] for i in idx[n_train:n_train + n_val]}
    test_subjects = {subjects[i] for i in idx[n_train + n_val:]}

    def files_for(subject_set):
        out = []
        for session, m in meta.items():
            if m["subject"] in subject_set:
                out.append(os.path.join(data_dir, f"{session}.npy"))
        return sorted(out)

    train_files = files_for(train_subjects)
    val_files = files_for(val_subjects)
    test_files = files_for(test_subjects)

    return {
        "train_files": train_files, "val_files": val_files, "test_files": test_files,
        "train_subjects": sorted(train_subjects, key=lambda s: int(s[1:])),
        "val_subjects": sorted(val_subjects, key=lambda s: int(s[1:])),
        "test_subjects": sorted(test_subjects, key=lambda s: int(s[1:])),
        "n_total_subjects": len(subjects),
    }
