"""Velocity-channel input conditions (PREREGISTRATION_12)."""
import numpy as np

SAG = [0, 2, 5, 6, 8, 11, 12]  # pelvis_tilt, hip_flexion_r, knee_r, ankle_r, hip_flexion_l, knee_l, ankle_l
KINDS = {"V1": ([11], False), "V3": ([8, 11, 12], False), "V7": (SAG, False), "V14": (list(range(14)), False), "V14s": (list(range(14)), True)}


def velocity(Z):
    v = np.diff(Z, axis=1)
    return np.concatenate([v[:, :1], v], axis=1)  # v_0 := v_1


def fit_stats(Z_train, idx):
    v = velocity(Z_train)[:, :, idx]
    return {"idx": idx, "mean": v.mean((0, 1)), "std": v.std((0, 1)) + 1e-8}


def augment(Z, stats, shuffle, seed):
    v = (velocity(Z)[:, :, stats["idx"]] - stats["mean"]) / stats["std"]
    if shuffle:
        v = v[np.random.RandomState(seed).permutation(len(Z))]
    return np.concatenate([Z, v.astype(np.float32)], axis=2).astype(np.float32)
