"""Unsupervised (label-free) streaming phase estimation for quasi-periodic movement.

Pipeline (PREREGISTRATION_22): per-frame features (e.g. RTRBM hidden probabilities) -> a 2-D plane learned without
labels (PCA2 or the jPCA rotational plane of Churchland et al. 2012) -> raw phase psi_t = atan2 of the plane
coordinates, oriented so that it increases on average -> optional second-order phase-locked loop (PLL) -> optional
two-parameter calibration (sign, offset) against a reference phase. Only the calibration ever sees labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

TWO_PI = 2.0 * np.pi


def wrap(x):
    """Wrap angles to (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(x, dtype=np.float64), TWO_PI)


def _skew_basis(k: int):
    basis = []
    for i in range(k):
        for j in range(i + 1, k):
            b = np.zeros((k, k))
            b[i, j], b[j, i] = 1.0, -1.0
            basis.append(b)
    return basis


def fit_skew(X: np.ndarray, dX: np.ndarray) -> np.ndarray:
    """Least-squares skew-symmetric M minimising ||dX - X M||_F (jPCA, Churchland et al. 2012)."""
    k = X.shape[1]
    basis = _skew_basis(k)
    A = np.stack([(X @ b).ravel() for b in basis], axis=1)
    coef, *_ = np.linalg.lstsq(A, dX.ravel(), rcond=None)
    return sum(c * b for c, b in zip(coef, basis))


@dataclass
class PlaneProjector:
    """Label-free 2-D plane for phase readout.

    method: "pca2" (top two principal components) or "jpca" (rotational plane of the skew-symmetric dynamics fit
    within the top `k` principal components).
    """
    method: str = "pca2"
    k: int = 6
    mean_: Optional[np.ndarray] = None
    basis_: Optional[np.ndarray] = None      # (n_features, 2)
    direction_: int = 1
    median_radius_: float = 1.0
    scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, X_prev: Optional[np.ndarray] = None, scale: Optional[np.ndarray] = None):
        """X: (N, d) features at training frames; X_prev: the same features one frame earlier (needed for jpca and
        for the label-free direction). scale: optional per-feature divisor applied before everything."""
        X = np.asarray(X, np.float64)
        self.scale_ = None if scale is None else np.asarray(scale, np.float64)
        if self.scale_ is not None:
            X = X / self.scale_
            X_prev = None if X_prev is None else np.asarray(X_prev, np.float64) / self.scale_
        self.mean_ = X.mean(0)
        Xc = X - self.mean_
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        if self.method == "pca2":
            self.basis_ = vt[:2].T
        elif self.method == "jpca":
            if X_prev is None:
                raise ValueError("jpca needs X_prev")
            V = vt[:self.k].T
            Y = Xc @ V
            dY = (X - X_prev) @ V
            M = fit_skew(Y, dY)
            ev, evec = np.linalg.eig(M)
            i = int(np.argmax(np.abs(ev.imag)))
            u, w = evec[:, i].real, evec[:, i].imag
            u = u / np.linalg.norm(u)
            w = w - (w @ u) * u
            w = w / np.linalg.norm(w)
            self.basis_ = V @ np.stack([u, w], axis=1)
        else:
            raise ValueError(self.method)
        self.direction_ = 1
        if X_prev is not None:
            d = wrap(self._raw(X, scaled=True) - self._raw(X_prev, scaled=True))
            self.direction_ = 1 if d.mean() >= 0 else -1
        z = (X - self.mean_) @ self.basis_
        self.median_radius_ = float(np.median(np.hypot(z[:, 0], z[:, 1])))
        return self

    def _raw(self, X, scaled=False):
        X = np.asarray(X, np.float64)
        if not scaled and self.scale_ is not None:
            X = X / self.scale_
        z = (X - self.mean_) @ self.basis_
        return np.arctan2(z[..., 1], z[..., 0])

    def transform(self, X: np.ndarray):
        """returns (psi, radius / median training radius) for each row of X."""
        X = np.asarray(X, np.float64)
        if self.scale_ is not None:
            X = X / self.scale_
        z = (X - self.mean_) @ self.basis_
        psi = self.direction_ * np.arctan2(z[..., 1], z[..., 0])
        return np.mod(psi, TWO_PI), np.hypot(z[..., 0], z[..., 1]) / self.median_radius_


@dataclass
class PLL:
    """Second-order phase-locked loop: phi- = phi + w dt; e = wrap(psi - phi-); phi = phi- + k1 g e; w += k2 g e / dt.
    k1 = 2 zeta wn dt, k2 = (wn dt)^2; g = 1 or min(1, radius) when weighted."""
    wn: float = 4.0
    zeta: float = 0.707
    fs: float = 60.0
    weighted: bool = False
    w0: float = TWO_PI / 1.1
    wmin: float = TWO_PI * 0.3
    wmax: float = TWO_PI * 3.0
    phi: Optional[float] = None
    w: float = field(default=TWO_PI / 1.1)

    def reset(self):
        self.phi, self.w = None, self.w0

    def step(self, psi: float, radius: float = 1.0) -> float:
        dt = 1.0 / self.fs
        if self.phi is None:
            self.phi = float(psi) % TWO_PI
            return self.phi
        k1, k2 = 2.0 * self.zeta * self.wn * dt, (self.wn * dt) ** 2
        g = min(1.0, radius) if self.weighted else 1.0
        pred = self.phi + self.w * dt
        e = float(wrap(psi - pred))
        self.phi = (pred + k1 * g * e) % TWO_PI
        self.w = min(max(self.w + k2 * g * e / dt, self.wmin), self.wmax)
        return self.phi

    def run(self, psi: Sequence[float], radius: Optional[Sequence[float]] = None) -> np.ndarray:
        """whole trial from a reset state; same arithmetic as repeated step() (numba-compiled when available)."""
        self.reset()
        psi = np.ascontiguousarray(psi, np.float64)
        r = np.ones(len(psi)) if radius is None else np.ascontiguousarray(radius, np.float64)
        out, phi, w = _pll_run(psi, r, float(self.wn), float(self.zeta), float(self.fs), bool(self.weighted),
                               float(self.w0), float(self.wmin), float(self.wmax))
        if len(psi):
            self.phi, self.w = phi, w
        return out


def _pll_run_py(psi, r, wn, zeta, fs, weighted, w0, wmin, wmax):
    n = len(psi)
    out = np.empty(n)
    dt = 1.0 / fs
    k1, k2 = 2.0 * zeta * wn * dt, (wn * dt) ** 2
    phi, w = 0.0, w0
    for t in range(n):
        if t == 0:
            phi = psi[0] % TWO_PI
        else:
            g = min(1.0, r[t]) if weighted else 1.0
            pred = phi + w * dt
            x = psi[t] - pred
            e = np.pi - ((np.pi - x) % TWO_PI)
            phi = (pred + k1 * g * e) % TWO_PI
            w = min(max(w + k2 * g * e / dt, wmin), wmax)
        out[t] = phi
    return out, phi, w


try:
    from numba import njit
    _pll_run = njit(cache=False)(_pll_run_py)
except Exception:  # pragma: no cover - numba is optional
    _pll_run = _pll_run_py


def calibrate(psi, true_pct, max_n=50000, seed=0, signs=(1, -1)):
    """(sign, offset) minimising mean circular absolute error to a reference phase in percent (batch 21 rule)."""
    psi = np.asarray(psi, np.float64)
    tp = TWO_PI * np.asarray(true_pct, np.float64) / 100.0
    sub = np.arange(len(psi))
    if len(sub) > max_n:
        sub = np.sort(np.random.RandomState(seed).choice(len(psi), max_n, replace=False))
    grid = np.arange(720) * TWO_PI / 720
    best = (np.inf, 1, 0.0)
    for s in signs:
        d_sub = wrap(tp[sub] - s * psi[sub])
        g0 = grid[int(np.argmin([np.abs(wrap(d_sub - g)).mean() for g in grid]))]
        d_all = wrap(tp - s * psi)
        fine = g0 + np.linspace(-TWO_PI / 720, TWO_PI / 720, 200)
        e2 = np.array([np.abs(wrap(d_all - g)).mean() for g in fine])
        k = int(np.argmin(e2))
        if e2[k] < best[0]:
            best = (float(e2[k]), s, float(np.mod(fine[k], TWO_PI)))
    return best[1], best[2]


def apply_calibration(psi, sign, offset):
    return np.mod(sign * np.asarray(psi, np.float64) + offset, TWO_PI)


class UnsupervisedPhaseEstimator:
    """Streaming label-free phase estimator on top of any per-frame feature extractor.

    Typical use with an RTRBM: features are hidden probabilities from StreamingEncoder.step (or model.forward on
    a whole trial). fit() learns the plane from unlabeled training features; calibrate() (optional) fits the
    two-parameter map to a reference phase; step() returns the phase for one new frame.
    """

    def __init__(self, plane: str = "pca2", tracker: Optional[dict] = None, k: int = 6, fs: float = 60.0):
        self.projector = PlaneProjector(method=plane, k=k)
        self.tracker = None if tracker is None else PLL(fs=fs, **tracker)
        self.sign, self.offset = 1, 0.0
        if self.tracker is not None:
            self.tracker.reset()

    def fit(self, X, X_prev=None, scale=None):
        self.projector.fit(X, X_prev, scale)
        return self

    def raw_phase(self, X):
        return self.projector.transform(X)

    def track(self, psi, radius):
        """phase of one trial (arrays over consecutive frames), tracker reset at the start."""
        if self.tracker is None:
            return np.asarray(psi, np.float64)
        return self.tracker.run(psi, radius)

    def calibrate(self, phase, true_pct):
        self.sign, self.offset = calibrate(phase, true_pct)
        return self

    def reset(self):
        if self.tracker is not None:
            self.tracker.reset()

    def step(self, x) -> float:
        """phase (radians, calibrated) for one frame's feature vector x."""
        psi, r = self.projector.transform(np.asarray(x)[None, :])
        p = float(psi[0]) if self.tracker is None else self.tracker.step(float(psi[0]), float(r[0]))
        return float(apply_calibration(p, self.sign, self.offset))

    def phase_trial(self, X) -> np.ndarray:
        """calibrated phase for every frame of one trial (batch equivalent of reset + step)."""
        psi, r = self.projector.transform(X)
        return apply_calibration(self.track(psi, r), self.sign, self.offset)
