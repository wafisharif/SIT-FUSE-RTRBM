"""Regression test: energy() of every learned-variance Gaussian RTRBM variant must equal
the exact Gaussian-Bernoulli free energy F(v) = sum (v-a)^2/(2 sigma^2) - sum_j softplus(.),
checked against brute-force enumeration of all 2^n_h hidden states.

Added after maintainer review of learnergy PR #74 flagged the sign of the quadratic term
(the code previously returned -quadratic - softplus).
"""
import itertools
import logging

import torch

import learnergy.utils.constants as c
from sit_fuse_rtrbm.temporal.rt_crbm_full_variance_gaussian_rbm import RTCRBMFullVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_crbm_variance_gaussian_rbm import RTCRBMVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_gated_variance_gaussian_rbm import RTGatedVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM

logging.disable(logging.CRITICAL)

NV, NH, ORDER, B = 4, 3, 2, 5


def _brute_force_free_energy(v, a_vec, bias, W, sigma_sq):
    out = []
    for n in range(v.shape[0]):
        terms = []
        for hs in itertools.product([0.0, 1.0], repeat=NH):
            h = torch.tensor(hs)
            e = (((v[n] - a_vec[n]) ** 2) / (2 * sigma_sq)).sum() - (h * bias[n]).sum() - ((v[n] / sigma_sq) @ W @ h)
            terms.append(-e)
        out.append(-torch.logsumexp(torch.stack(terms), 0))
    return torch.stack(out)


def _randomize(model):
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(0, 0.4)
        model.sigma.copy_(torch.tensor([0.7, 1.3, 0.9, 1.1]))


def test_variance_gaussian_energy_is_exact_free_energy():
    torch.manual_seed(0)
    m = RTVarianceGaussianRBM(n_visible=NV, n_hidden=NH)
    _randomize(m)
    v, h_prev = torch.randn(B, NV), torch.rand(B, NH)
    bias = h_prev @ m.W_prime.T + m.b
    exact = _brute_force_free_energy(v, m.a.expand(B, -1), bias, m.W, m.sigma**2 + c.EPSILON)
    assert torch.allclose(m.energy(v, h_prev), exact, atol=1e-4)


def test_gated_energy_is_exact_free_energy():
    torch.manual_seed(1)
    m = RTGatedVarianceGaussianRBM(n_visible=NV, n_hidden=NH)
    _randomize(m)
    v, h_prev, c_prev = torch.randn(B, NV), torch.rand(B, NH), torch.randn(B, NH) * 0.3
    rb, _ = m.gate_step(v, h_prev, c_prev)
    exact = _brute_force_free_energy(v, m.a.expand(B, -1), rb + m.b, m.W, m.sigma**2 + c.EPSILON)
    assert torch.allclose(m.energy(v, h_prev, c_prev), exact, atol=1e-4)


def test_crbm_energy_is_exact_free_energy():
    torch.manual_seed(2)
    m = RTCRBMVarianceGaussianRBM(n_visible=NV, n_hidden=NH, order=ORDER)
    _randomize(m)
    v, v_hist = torch.randn(B, NV), torch.randn(B, ORDER * NV)
    exact = _brute_force_free_energy(
        v, m.a.expand(B, -1), m.dynamic_hidden_bias(v_hist), m.W, m.sigma**2 + c.EPSILON
    )
    assert torch.allclose(m.energy(v, v_hist), exact, atol=1e-4)


def test_crbm_full_energy_is_exact_free_energy():
    torch.manual_seed(3)
    m = RTCRBMFullVarianceGaussianRBM(n_visible=NV, n_hidden=NH, order=ORDER)
    _randomize(m)
    v, v_hist = torch.randn(B, NV), torch.randn(B, ORDER * NV)
    a_hat, b_hat = m.dynamic_biases(v_hist)
    exact = _brute_force_free_energy(v, a_hat, b_hat, m.W, m.sigma**2 + c.EPSILON)
    assert torch.allclose(m.energy(v, v_hist), exact, atol=1e-4)


def _bf(v, a_term, bias, W):
    out = []
    for n in range(v.shape[0]):
        terms = []
        for hs in itertools.product([0.0, 1.0], repeat=NH):
            h = torch.tensor(hs)
            terms.append(-(a_term[n] - (h * bias[n]).sum() - (v[n] @ W @ h)))
        out.append(-torch.logsumexp(torch.stack(terms), 0))
    return torch.stack(out)


def test_fixed_variance_and_bernoulli_energy_match_free_energy():
    from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
    from sit_fuse_rtrbm.temporal.rtrbm import RTRBM

    torch.manual_seed(1)
    for cls, bern in ((RTGaussianRBM, False), (RTRBM, True)):
        m = cls(n_visible=NV, n_hidden=NH) if bern else cls(n_visible=NV, n_hidden=NH, normalize=False, input_normalize=False)
        with torch.no_grad():
            for p_ in m.parameters():
                p_.normal_(0, 0.4)
        v = (torch.rand(B, NV) > 0.5).float() if bern else torch.randn(B, NV)
        h_prev = torch.rand(B, NH)
        bias = h_prev @ m.W_prime.t() + m.b
        a_term = -(v @ m.a) if bern else 0.5 * ((v - m.a) ** 2).sum(1)
        ref = _bf(v, a_term, bias, m.W.detach())
        assert torch.allclose(m.energy(v, h_prev).detach(), ref.detach(), atol=1e-4)
