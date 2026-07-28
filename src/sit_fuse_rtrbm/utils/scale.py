import numpy as np

# Mirrors learnergy.utils.constants.EPSILON's role: prevents division by
# zero when a feature's max equals its min (e.g. a constant channel).
EPSILON = 1e-10


def fit_minmax_scale(data: np.ndarray, feature_axis: int = -1):
    axes = tuple(i for i in range(data.ndim) if i != feature_axis % data.ndim)
    d_min = data.min(axis=axes, keepdims=True)
    d_max = data.max(axis=axes, keepdims=True)
    return d_min, d_max


def apply_minmax_scale(data: np.ndarray, d_min: np.ndarray, d_max: np.ndarray):
    return (data - d_min) / (d_max - d_min + EPSILON)


def minmax_scale(data: np.ndarray, feature_axis: int = -1):
    d_min, d_max = fit_minmax_scale(data, feature_axis=feature_axis)
    scaled = apply_minmax_scale(data, d_min, d_max)
    return scaled, d_min, d_max
