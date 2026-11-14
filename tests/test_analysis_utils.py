import logging

import numpy as np
import pytest
import torch

from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
from sit_fuse_rtrbm.utils.analysis import auroc, mean_field_impute, stratified_fraction, window_scores

logging.disable(logging.CRITICAL)


def _model():
    torch.manual_seed(0)
    return RTVarianceGaussianRBM(n_visible=5, n_hidden=4, learning_rate=0.1)


def test_auroc_known_values():
    assert auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 1.0
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 0.0
    assert auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    with pytest.raises(ValueError):
        auroc(np.array([]), np.array([1.0]))


def test_window_scores_shapes_and_finite():
    m = _model()
    x = np.random.RandomState(0).randn(7, 6, 5).astype(np.float32)
    s = window_scores(m, x)
    assert set(s) == {"fe", "pe", "re"}
    for v in s.values():
        assert v.shape == (7,) and np.isfinite(v).all()


def test_window_scores_fe_matches_energy_step():
    m = _model()
    x = np.random.RandomState(1).randn(3, 1, 5).astype(np.float32)
    with torch.no_grad():
        direct = m.energy(torch.as_tensor(x[:, 0]), m.h0.unsqueeze(0).expand(3, -1)).numpy()
    assert np.allclose(window_scores(m, x)["fe"], direct, atol=1e-5)


def test_impute_empty_mask_returns_input_and_observed_clamped():
    m = _model()
    x = np.random.RandomState(2).randn(4, 6, 5).astype(np.float32)
    assert np.allclose(mean_field_impute(m, x, np.zeros(x.shape, bool)), x)
    mask = np.zeros(x.shape, bool)
    mask[:, 2, :] = True
    mask[:, :, 1] = True
    y = mean_field_impute(m, x, mask)
    assert np.isfinite(y).all() and np.allclose(y[~mask], x[~mask])
    assert not np.allclose(y[mask], 0.0)
    with pytest.raises(ValueError):
        mean_field_impute(m, x, mask[:, :, :4])


def test_stratified_fraction_min_and_determinism():
    y = np.array([0] * 100 + [1] * 10)
    a = stratified_fraction(y, 0.05, seed=3)
    assert (y[a] == 0).sum() == 5 and (y[a] == 1).sum() == 2
    assert np.array_equal(a, stratified_fraction(y, 0.05, seed=3))
    with pytest.raises(ValueError):
        stratified_fraction(y, 0.0, seed=0)
