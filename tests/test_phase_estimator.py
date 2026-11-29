"""Tests for sit_fuse_rtrbm.temporal.phase_estimator (PREREGISTRATION_22)."""
import numpy as np
import pytest

from sit_fuse_rtrbm.temporal.phase_estimator import (PLL, PlaneProjector, UnsupervisedPhaseEstimator, apply_calibration,
                                                     calibrate, fit_skew, wrap)

FS = 60.0


def circ_pct(a, b_rad):
    return np.abs(wrap(a - b_rad)) / (2 * np.pi) * 100


def rot_data(n=6000, f=1.0, seed=0, big_static=5.0):
    """6-D data: a unit rotation in dims (2, 4) plus a large slowly drifting non-rotational component in dims 0, 1."""
    rng = np.random.RandomState(seed)
    t = np.arange(n) / FS
    th = 2 * np.pi * f * t
    X = rng.normal(0, 0.05, (n, 6))
    X[:, 2] += np.cos(th); X[:, 4] += np.sin(th)
    X[:, 0] += big_static * np.sin(2 * np.pi * 0.03 * t)          # slow drift, not rotational at gait frequency
    X[:, 1] += big_static * 0.8 * np.sin(2 * np.pi * 0.05 * t + 1)
    return X, np.mod(th, 2 * np.pi)


def test_wrap():
    assert np.isclose(wrap(3 * np.pi), np.pi) and np.isclose(wrap(-np.pi / 3), -np.pi / 3)


def test_fit_skew_recovers_generator():
    rng = np.random.RandomState(1)
    A = rng.normal(size=(4, 4)); M = A - A.T
    X = rng.normal(size=(5000, 4))
    dX = X @ M + rng.normal(0, 1e-3, X.shape)
    assert np.allclose(fit_skew(X, dX), M, atol=1e-3)


def test_jpca_finds_rotational_plane_where_pca2_does_not():
    X, th = rot_data()
    Xp = np.vstack([X[:1], X[:-1]])
    errs = {}
    for m in ("pca2", "jpca"):
        pp = PlaneProjector(method=m).fit(X[1:], Xp[1:])
        psi, _ = pp.transform(X[1:])
        s, d = calibrate(psi, th[1:] / (2 * np.pi) * 100)
        errs[m] = circ_pct(apply_calibration(psi, s, d), th[1:]).mean()
    assert errs["jpca"] < 2.0, errs
    assert errs["pca2"] > 10.0, errs


def test_direction_is_label_free_and_follows_time():
    X, th = rot_data(big_static=0.0)
    for Xs in (X, X[::-1].copy()):
        Xp = np.vstack([Xs[:1], Xs[:-1]])
        pp = PlaneProjector(method="pca2").fit(Xs[1:], Xp[1:])
        psi, _ = pp.transform(Xs[1:])
        assert wrap(np.diff(psi)).mean() > 0


def test_pll_run_equals_step_loop_and_locks():
    t = np.arange(int(40 * FS)) / FS
    f = np.where(t < 20, 0.8, 1.1)
    true = np.mod(np.cumsum(2 * np.pi * f / FS), 2 * np.pi)
    psi = np.mod(true + np.random.RandomState(2).normal(0, 0.3, len(t)), 2 * np.pi)
    for weighted in (False, True):
        r = np.random.RandomState(3).uniform(0.3, 1.5, len(t))
        p = PLL(wn=4.0, weighted=weighted)
        a = p.run(psi, r)
        p.reset(); b = np.array([p.step(x, y) for x, y in zip(psi, r)])
        assert np.max(np.abs(wrap(a - b))) < 1e-9
    p = PLL(wn=4.0)
    out = p.run(psi)
    late = t > 30
    raw_err = circ_pct(psi[late], true[late]).mean(); trk_err = circ_pct(out[late], true[late]).mean()
    assert trk_err < 0.6 * raw_err, (raw_err, trk_err)
    assert abs(p.w / (2 * np.pi) - 1.1) < 0.05


def test_estimator_step_equals_phase_trial():
    X, th = rot_data(n=3000, big_static=1.0)
    Xp = np.vstack([X[:1], X[:-1]])
    for tracker in (None, dict(wn=8.0, weighted=True)):
        est = UnsupervisedPhaseEstimator(plane="jpca", tracker=tracker).fit(X[1:], Xp[1:])
        est.calibrate(est.track(*est.raw_phase(X)), th / (2 * np.pi) * 100)
        a = est.phase_trial(X)
        est.reset(); b = np.array([est.step(x) for x in X])
        assert np.max(np.abs(wrap(a - b))) < 1e-9


def test_calibrate_sign_offset():
    rng = np.random.RandomState(5)
    tp = rng.uniform(0, 100, 5000)
    psi = -(2 * np.pi * tp / 100) + 2.0
    s, d = calibrate(psi, tp)
    assert s == -1 and circ_pct(apply_calibration(psi, s, d), 2 * np.pi * tp / 100).max() < 0.2


def test_jpca_requires_prev():
    with pytest.raises(ValueError):
        PlaneProjector(method="jpca").fit(np.random.randn(100, 6))


def test_harmonic_selection_picks_stride_plane_over_step_plane():
    """left/right channels in anti-phase: the dominant (fastest) rotation is the step cycle, harmonic selection must
    recover the stride cycle (PREREGISTRATION_26)."""
    rng = np.random.RandomState(7)
    n = 8000
    t = np.arange(n) / FS
    th = 2 * np.pi * 0.9 * t
    L = np.stack([np.cos(th), np.sin(th)], 1)                 # left leg: stride rotation
    Rr = -L                                                   # right leg: half a cycle later
    step = 3.0 * np.stack([np.cos(2 * th), np.sin(2 * th)], 1)  # large symmetric step-frequency component
    X = np.concatenate([L + step[:, :1], Rr + step[:, :1], step], 1) + rng.normal(0, 0.05, (n, 6))
    Xp = np.vstack([X[:1], X[:-1]])
    errs = {}
    for sel in ("dominant", "harmonic"):
        pp = PlaneProjector(method="jpca", select=sel).fit(X[1:], Xp[1:])
        psi, _ = pp.transform(X[1:])
        cyc = (np.unwrap(psi)[-1] - np.unwrap(psi)[0]) / (th[-1] - th[1])
        s, d = calibrate(psi, np.mod(th[1:], 2 * np.pi) / (2 * np.pi) * 100)
        errs[sel] = (round(cyc, 2), circ_pct(apply_calibration(psi, s, d), np.mod(th[1:], 2 * np.pi)).mean())
    assert abs(errs["dominant"][0] - 2) < 0.1, errs     # step-locked
    assert abs(errs["harmonic"][0] - 1) < 0.05, errs    # stride-locked
    assert errs["harmonic"][1] < 3.0, errs


def test_dominant_default_unchanged():
    X, th = rot_data()
    Xp = np.vstack([X[:1], X[:-1]])
    a = PlaneProjector(method="jpca").fit(X[1:], Xp[1:]).basis_
    b = PlaneProjector(method="jpca", select="dominant").fit(X[1:], Xp[1:]).basis_
    assert np.array_equal(a, b)
