"""Shared helpers for round-2 experiments (see notes/PREREGISTRATION_round2.md).

pred_prior(): one-step-ahead prior prediction of v_t from the model, WITHOUT looking at v_t.
reference_predictors(): train-mean / persistence / AR(k)-ridge on the same test windows and t-range.
All quantities are in standardised units; skill = 1 - MSE / MSE(train-mean predictor).
"""
import numpy as np, torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge

T0 = 5  # first scored timestep (CRBM order=5 needs 5 frames of history; same range for every model)


def pred_prior(m, kind, x):
    """x: (N,T,NV) float tensor. kind in {'rnn','crbm'}. Returns (N,T,NV) prior-mean prediction of every frame
    (rnn: a + W sigmoid(b + W' h_{t-1}); crbm: a + W sigmoid(b + B hist)). Frames t<T0 are returned but not scored."""
    N, T, NV = x.shape
    out = []
    with torch.no_grad():
        if kind == "rnn":
            h_prev = m.h0.unsqueeze(0).expand(N, -1)
            for t in range(T):
                prior = torch.sigmoid(F.linear(h_prev, m.W_prime, m.b))
                out.append(F.linear(prior, m.W, m.a).unsqueeze(1))
                probs, _ = m.hidden_sampling(x[:, t, :], h_prev)
                h_prev = probs
        elif kind == "crbm":
            for t in range(T):
                hist = m._history_window(x, t)
                prior = torch.sigmoid(m.dynamic_hidden_bias(hist))
                out.append(F.linear(prior, m.W, m.a).unsqueeze(1))
        else:
            raise ValueError(kind)
    return torch.cat(out, dim=1)


def pred_metrics(x, pred):
    """x, pred: (N,T,NV) arrays/tensors. Scored on t>=T0. Returns mse (mean over windows,t,channels) and skill vs zero predictor."""
    x = np.asarray(x)[:, T0:, :]
    pred = np.asarray(pred)[:, T0:, :]
    mse = float(((x - pred) ** 2).mean())
    mse0 = float((x ** 2).mean())
    return {"pred_mse": mse, "pred_mse_zero": mse0, "pred_skill": 1.0 - mse / mse0}


def lagged(w, k):
    """w: (N,T,NV). Returns features (N*(T-T0), k*NV) of the k previous frames and targets (N*(T-T0), NV) for t>=T0."""
    N, T, NV = w.shape
    X = np.concatenate([w[:, T0 - j - 1 : T - j - 1, :] for j in range(k)], axis=2)  # frame t-1, t-2, ...
    Y = w[:, T0:, :]
    return X.reshape(-1, k * NV), Y.reshape(-1, NV)


def reference_predictors(train_w, test_w, alpha=1.0):
    """Reference predictions on test windows (all return (N,T,NV) arrays with frames t<T0 zero-filled)."""
    N, T, NV = test_w.shape
    refs = {}
    zero = np.zeros_like(test_w)
    refs["mean"] = zero
    pers = np.zeros_like(test_w)
    pers[:, 1:, :] = test_w[:, :-1, :]
    refs["persistence"] = pers
    for k in (1, 5):
        Xtr, Ytr = lagged(train_w, k)
        r = Ridge(alpha=alpha).fit(Xtr, Ytr)
        Xte, _ = lagged(test_w, k)
        p = np.zeros_like(test_w)
        p[:, T0:, :] = r.predict(Xte).reshape(N, T - T0, NV)
        refs[f"ar{k}_ridge"] = p
    return refs
