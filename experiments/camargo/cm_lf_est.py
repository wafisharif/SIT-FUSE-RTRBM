"""Batch 21 (PREREGISTRATION_21 + Amendments 1-2): label-free phase estimators, calibration and circular error.
All estimators are causal: the value at frame t uses frames <= t only."""
import numpy as np
import pandas as pd
from numba import njit

FS = 60.0
WIN = 120            # trailing window, 2 s
TAU_INT = 1.0        # leaky-integral time constant, s
EPS = 1e-6
TWO_PI = 2.0 * np.pi


def wrap(x):
    """wrap to (-pi, pi]."""
    return np.pi - np.mod(np.pi - x, TWO_PI)


def circ_err_pct(pred_rad, true_pct):
    """circular absolute error in % of the gait cycle."""
    return np.abs(wrap(pred_rad - TWO_PI * true_pct / 100.0)) / TWO_PI * 100.0


def _trail(x):
    s = pd.Series(x)
    mx = s.rolling(WIN, min_periods=1).max().values
    mn = s.rolling(WIN, min_periods=1).min().values
    return (mx + mn) / 2.0, np.maximum((mx - mn) / 2.0, EPS)


def norm_trailing(x):
    c, r = _trail(x)
    return (x - c) / r


def pp_vel(theta):
    th = np.asarray(theta, np.float64)
    v = np.zeros_like(th)
    v[1:] = th[1:] - th[:-1]
    return np.arctan2(-norm_trailing(v), norm_trailing(th))


def leaky_integral(x, dt=1.0 / FS, tau=TAU_INT):
    a = np.exp(-dt / tau)
    out = np.empty_like(x)
    acc = 0.0
    for t in range(len(x)):
        acc = a * acc + x[t] * dt
        out[t] = acc
    return out


def pp_int(theta):
    th = np.asarray(theta, np.float64)
    c, r = _trail(th)
    I = leaky_integral(th - c)
    return np.arctan2(norm_trailing(I), (th - c) / r)


def ao_gains(tau_w, tau_a):
    """Ronsse et al. synthesis rules (Eqs. 16-18): eta = 2/tau_a, nu_w = 20/tau_w^2, nu_phi = sqrt(24.2 nu_w)."""
    nu_w = 20.0 / tau_w ** 2
    return np.sqrt(24.2 * nu_w), nu_w, 2.0 / tau_a


@njit(cache=True)
def _ao(x, nu_phi, nu_w, eta, K, sub, fs, w0, wmin, wmax, a_init, a_floor):
    n = len(x)
    out = np.empty(n)
    phi = np.zeros(K + 1)
    alpha = np.full(K + 1, a_init)
    alpha[0] = 0.0
    w = w0
    dt = 1.0 / (fs * sub)
    nclamp = 0
    for t in range(n):
        for _ in range(sub):
            est = alpha[0]
            for i in range(1, K + 1):
                est += alpha[i] * np.sin(phi[i])
            F = x[t] - est
            A = 0.0
            for i in range(1, K + 1):
                A += abs(alpha[i])
            if A < a_floor:
                A = a_floor
            dphi = np.empty(K + 1)
            for i in range(1, K + 1):
                dphi[i] = i * w + nu_phi * F / A * np.cos(phi[i])
            dw = nu_w * F / A * np.cos(phi[1])
            da0 = eta * F
            dal = np.empty(K + 1)
            for i in range(1, K + 1):
                dal[i] = eta * F * np.sin(phi[i])
            for i in range(1, K + 1):
                phi[i] += dt * dphi[i]
                alpha[i] += dt * dal[i]
            alpha[0] += dt * da0
            w += dt * dw
            if w < wmin:
                w = wmin; nclamp += 1
            elif w > wmax:
                w = wmax; nclamp += 1
        out[t] = phi[1] % (2.0 * np.pi)
    return out, nclamp


def ao(theta_std, tau_w, tau_a, K=3, sub=10):
    """phase of the main harmonic (Amendment 1); returns (psi, number of clamp events)."""
    nu_phi, nu_w, eta = ao_gains(tau_w, tau_a)
    return _ao(np.ascontiguousarray(theta_std, np.float64), nu_phi, nu_w, eta, K, sub, FS,
               TWO_PI / 1.1, TWO_PI * 0.3, TWO_PI * 3.0, 0.1, 0.05)


def calibrate(psi, true_pct, max_n=50000, seed=0, signs=(1, -1)):
    """(s, delta) minimising mean circular abs error (Amendment 2, item 3); signs=(s,) fixes the sign."""
    psi = np.asarray(psi, np.float64); tp = TWO_PI * np.asarray(true_pct, np.float64) / 100.0
    sub = np.arange(len(psi))
    if len(sub) > max_n:
        sub = np.sort(np.random.RandomState(seed).choice(len(psi), max_n, replace=False))
    grid = np.arange(720) * TWO_PI / 720
    best = (np.inf, 1, 0.0)
    for s in signs:
        d_sub = wrap(tp[sub] - s * psi[sub])
        errs = np.array([np.abs(wrap(d_sub - g)).mean() for g in grid])
        g0 = grid[int(np.argmin(errs))]
        d_all = wrap(tp - s * psi)
        fine = g0 + np.linspace(-TWO_PI / 720, TWO_PI / 720, 200)
        e2 = np.array([np.abs(wrap(d_all - g)).mean() for g in fine])
        k = int(np.argmin(e2))
        if e2[k] < best[0]:
            best = (float(e2[k]), s, float(np.mod(fine[k], TWO_PI)))
    return best[1], best[2]


def apply_cal(psi, s, delta):
    return np.mod(s * np.asarray(psi, np.float64) + delta, TWO_PI)
