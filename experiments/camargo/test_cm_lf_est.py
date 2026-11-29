"""Unit tests for cm_lf_est (batch 21). Run: python3 -m pytest -q test_cm_lf_est.py"""
import numpy as np
import cm_lf_est as E

FS = E.FS


def sine(f, secs, harm=False, seed=0):
    t = np.arange(int(secs * FS)) / FS
    x = np.sin(2 * np.pi * f * t)
    if harm:
        x = x + 0.4 * np.sin(2 * 2 * np.pi * f * t + 0.7) + 0.15 * np.sin(3 * 2 * np.pi * f * t + 1.9)
    return t, x


def true_pct(f, t, off=0.0):
    return np.mod(100 * (f * t + off), 100)


def test_wrap_and_error():
    assert np.isclose(E.wrap(np.array([3 * np.pi]))[0], np.pi)
    assert np.isclose(E.wrap(np.array([-np.pi / 2]))[0], -np.pi / 2)
    assert np.isclose(E.circ_err_pct(np.array([0.0]), np.array([99.0]))[0], 1.0)
    assert np.isclose(E.circ_err_pct(np.array([np.pi]), np.array([0.0]))[0], 50.0)


def test_calibrate_recovers_sign_and_offset():
    rng = np.random.RandomState(1)
    tp = rng.uniform(0, 100, 20000)
    for s, d in ((1, 1.3), (-1, 4.0)):
        psi = s * (2 * np.pi * tp / 100 - d) + rng.normal(0, 0.02, len(tp))
        s_hat, d_hat = E.calibrate(psi, tp)
        assert s_hat == s
        err = E.circ_err_pct(E.apply_cal(psi, s_hat, d_hat), tp).mean()
        assert err < 0.5, err


def _cal_err(psi, tp, skip):
    s, d = E.calibrate(psi[skip:], tp[skip:])
    return E.circ_err_pct(E.apply_cal(psi[skip:], s, d), tp[skip:]).mean()


def test_portraits_linear_on_sine():
    t, x = sine(0.9, 30)
    tp = true_pct(0.9, t)
    assert _cal_err(E.pp_vel(20 * x + 5), tp, 240) < 1.0
    assert _cal_err(E.pp_int(20 * x + 5), tp, 600) < 2.0


def test_ao_converges_on_sine_and_harmonics():
    for harm in (False, True):
        t, x = sine(0.9, 60, harm)
        psi, ncl = E.ao(x, 1.0, 1.0)
        tp = true_pct(0.9, t)
        assert _cal_err(psi, tp, 30 * 60) < 2.0, harm
        assert ncl == 0


def ref_ao(x, tau_w, tau_a, K=3, sub=10):
    """plain-Python reference of Ronsse Eq. 6 (Amendment 1); returns (psi, omega in Hz per frame)."""
    nu_phi, nu_w, eta = E.ao_gains(tau_w, tau_a)
    phi = np.zeros(K + 1); al = np.full(K + 1, 0.1); al[0] = 0; w = 2 * np.pi / 1.1; dt = 1 / (FS * sub)
    ref, W = [], []
    for k in range(len(x)):
        for _ in range(sub):
            est = al[0] + sum(al[i] * np.sin(phi[i]) for i in range(1, K + 1))
            F = x[k] - est; A = max(sum(abs(al[i]) for i in range(1, K + 1)), 0.05)
            dphi = [0.0] + [i * w + nu_phi * F / A * np.cos(phi[i]) for i in range(1, K + 1)]
            dal = [0.0] + [eta * F * np.sin(phi[i]) for i in range(1, K + 1)]
            dw = nu_w * F / A * np.cos(phi[1])
            for i in range(1, K + 1):
                phi[i] += dt * dphi[i]; al[i] += dt * dal[i]
            al[0] += dt * eta * F; w += dt * dw
            w = min(max(w, 2 * np.pi * 0.3), 2 * np.pi * 3)
        ref.append(phi[1] % (2 * np.pi)); W.append(w / (2 * np.pi))
    return np.array(ref), np.array(W)


def test_ao_kernel_matches_reference_loop():
    t, x = sine(1.0, 8, True)
    psi, _ = E.ao(x, 2.0, 1.0)
    ref, _ = ref_ao(x, 2.0, 1.0)
    assert np.max(np.abs(E.wrap(ref - psi))) < 1e-9


def test_ao_frequency_time_constant():
    """frequency step 0.8 -> 1.0 Hz at 20 s; omega covers 63 % of the step after roughly tau_w (Ronsse Eq. 18)."""
    tau_w = 1.0
    t = np.arange(int(60 * FS)) / FS
    ph = np.where(t < 20, 2 * np.pi * 0.8 * t, 2 * np.pi * 0.8 * 20 + 2 * np.pi * 1.0 * (t - 20))
    _, W = ref_ao(np.sin(ph), tau_w, 1.0)
    before = W[(t > 17) & (t < 20)].mean(); after = W[t > 50].mean()
    assert abs(before - 0.8) < 0.03 and abs(after - 1.0) < 0.03, (before, after)
    Ws = np.convolve(W, np.ones(60) / 60, mode="same")
    cross = t[(t > 20) & (Ws >= before + 0.632 * (after - before))][0] - 20
    print("63% crossing after", cross, "s for tau_w", tau_w)
    assert 0.4 * tau_w < cross < 2.5 * tau_w, cross


def test_causality():
    rng = np.random.RandomState(3)
    t, x = sine(1.0, 20, True)
    y = x.copy(); y[700:] += rng.normal(0, 1, len(y) - 700)
    for f in (E.pp_vel, E.pp_int, lambda z: E.ao(z, 1.0, 1.0)[0]):
        a, b = f(x), f(y)
        assert np.array_equal(a[:700], b[:700])
