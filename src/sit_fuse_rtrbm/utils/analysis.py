"""Evaluation utilities for temporal RBMs: window-level novelty scores, mean-field imputation,
rank-based AUROC and label-fraction subsampling.

These generalise the scoring/imputation code used in the Camargo terrain studies
(experiments/camargo/cm_run.py, cm_e2.py). Models are any RT* class exposing ``h0``, ``W``, ``a``,
``b``, ``W_prime``, ``energy(v, h_prev)`` and ``hidden_sampling(v, h_prev)``.
"""
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata


def window_scores(model, x: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-window mean over time of three scores for windows ``x`` of shape (N, T, V).

    ``fe``: free energy ``model.energy(v_t, h_{t-1})`` (higher = less probable, i.e. more novel).
    ``pe``: squared error of the one-step-ahead prior prediction of v_t.
    ``re``: squared error of reconstructing v_t from its posterior hidden probabilities.
    The recurrent state is propagated with posterior probabilities.
    """
    n, steps, _ = x.shape
    xt = torch.as_tensor(x)
    fe, pe, re = [], [], []
    with torch.no_grad():
        h = model.h0.unsqueeze(0).expand(n, -1)
        for t in range(steps):
            v = xt[:, t, :]
            fe.append(model.energy(v, h))
            prior = torch.sigmoid(F.linear(h, model.W_prime, model.b))
            pe.append(((v - F.linear(prior, model.W, model.a)) ** 2).sum(1))
            probs, _ = model.hidden_sampling(v, h)
            re.append(((v - F.linear(probs, model.W, model.a)) ** 2).sum(1))
            h = probs
    return {k: torch.stack(v, 1).mean(1).numpy() for k, v in (("fe", fe), ("pe", pe), ("re", re))}


def mean_field_impute(model, x: np.ndarray, mask: np.ndarray, n_iter: int = 5) -> np.ndarray:
    """Fill entries where ``mask`` is True by alternating hidden inference and visible means.

    Observed entries stay clamped, masked entries start at 0 (the mean for standardised data) and the
    recurrent state is propagated. Returns an array shaped like ``x``.
    """
    if x.shape != mask.shape:
        raise ValueError("x and mask must have the same shape")
    if n_iter < 1:
        raise ValueError("n_iter must be >= 1")
    xt, mt = torch.as_tensor(x), torch.as_tensor(mask.astype(bool))
    n, steps, _ = x.shape
    out = []
    with torch.no_grad():
        h = model.h0.unsqueeze(0).expand(n, -1)
        for t in range(steps):
            xo, mk = xt[:, t, :], mt[:, t, :]
            v = torch.where(mk, torch.zeros_like(xo), xo)
            for _ in range(n_iter):
                probs, _ = model.hidden_sampling(v, h)
                v = torch.where(mk, F.linear(probs, model.W, model.a), xo)
            h, _ = model.hidden_sampling(v, h)
            out.append(v)
    return torch.stack(out, 1).numpy()


def auroc(negative: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a random ``positive`` score exceeds a random ``negative`` one (ties count 1/2)."""
    n1, n2 = len(negative), len(positive)
    if n1 == 0 or n2 == 0:
        raise ValueError("both score arrays must be non-empty")
    ranks = rankdata(np.concatenate([negative, positive]))
    return float((ranks[n1:].sum() - n2 * (n2 + 1) / 2) / (n1 * n2))


def stratified_fraction(labels: np.ndarray, fraction: float, seed: int, min_per_class: int = 2) -> np.ndarray:
    """Indices of a class-stratified random subset holding ``fraction`` of each class (at least ``min_per_class``)."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    rng = np.random.RandomState(seed)
    chosen = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        k = min(len(idx), max(min_per_class, int(round(fraction * len(idx)))))
        chosen.append(rng.choice(idx, k, replace=False))
    return np.sort(np.concatenate(chosen))
