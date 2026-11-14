"""Both CD negative-particle modes train, and training MSE is always measured on the mean reconstruction."""
import pytest
import torch

from sit_fuse_rtrbm.temporal.rt_crbm_variance_gaussian_rbm import RTCRBMVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_gated_variance_gaussian_rbm import RTGatedVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM


@pytest.mark.parametrize("cls", [RTVarianceGaussianRBM, RTGatedVarianceGaussianRBM, RTCRBMVarianceGaussianRBM])
@pytest.mark.parametrize("mode", ["mean", "sample"])
def test_fit_subseries_both_modes(cls, mode, monkeypatch):
    monkeypatch.setattr(RTVarianceGaussianRBM, "negative_particle", mode)
    torch.manual_seed(0)
    model = cls(n_visible=6, n_hidden=5)
    mse = model.fit_subseries(torch.randn(4, 8, 6))
    assert torch.isfinite(mse)


def test_sample_mode_returns_noisy_particle(monkeypatch):
    monkeypatch.setattr(RTVarianceGaussianRBM, "negative_particle", "sample")
    model = RTVarianceGaussianRBM(n_visible=6, n_hidden=5)
    h_prev = model.h0.unsqueeze(0).expand(4, -1)
    v = torch.randn(4, 6)
    *_, neg_v = model.gibbs_sampling(v, h_prev)
    assert not torch.allclose(neg_v, model._last_visible_mean)


def test_gated_negative_phase_uses_data_gate_context():
    """Gates must be conditioned on the data frame, not on the negative particle being scored."""
    torch.manual_seed(0)
    model = RTGatedVarianceGaussianRBM(n_visible=6, n_hidden=5)
    h = model.h0.unsqueeze(0).expand(4, -1)
    c = model.c0.unsqueeze(0).expand(4, -1)
    v, neg = torch.randn(4, 6), torch.randn(4, 6)
    fixed = model.energy(neg, h, c, gate_v=v)
    leaky = model.energy(neg, h, c)
    assert not torch.allclose(fixed, leaky)
    p_fixed, _, _ = model.hidden_sampling(neg, h, c, False, gate_v=v)
    ref_bias, _ = model.gate_step(v, h, c)
    sigma_sq = model.sigma ** 2 + 1e-8
    act = (neg / sigma_sq) @ model.W + model.b + ref_bias
    assert torch.allclose(p_fixed, torch.clamp(torch.sigmoid(act), 1e-6, 1 - 1e-6), atol=1e-5)


def test_fixed_variance_and_bernoulli_flags():
    import torch
    from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
    from sit_fuse_rtrbm.temporal.rtrbm import RTRBM

    torch.manual_seed(0)
    g = RTGaussianRBM(n_visible=6, n_hidden=4, normalize=False, input_normalize=False)
    v = torch.randn(5, 6)
    h = g.h0.unsqueeze(0).expand(5, -1)
    g.negative_particle = "mean"
    *_, neg_mean = g.gibbs_sampling(v, h)
    assert torch.allclose(neg_mean, g._last_visible_mean)
    g.negative_particle = "sample"
    *_, neg_s = g.gibbs_sampling(v, h)
    assert not torch.allclose(neg_s, g._last_visible_mean)
    g.negative_particle = "mean"
    seq = torch.randn(4, 5, 6)
    assert torch.isfinite(g.fit_subseries(seq))

    assert RTRBM.grad_clip_norm is None
    b = RTRBM(n_visible=6, n_hidden=4)
    b.grad_clip_norm = 1.0
    assert torch.isfinite(b.fit_subseries((torch.rand(4, 5, 6) > 0.5).float()))
