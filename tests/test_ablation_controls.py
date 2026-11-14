"""The W'=0 and memory-off controls used in the seed experiments must actually remove memory."""
import logging

import torch

from sit_fuse_rtrbm.temporal.rt_gated_variance_gaussian_rbm import RTGatedVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM

logging.disable(logging.CRITICAL)


def test_w0_control_stays_exactly_zero_and_wprime_lr_group_is_isolated():
    torch.manual_seed(0)
    m = RTVarianceGaussianRBM(n_visible=6, n_hidden=4, learning_rate=0.5)
    with torch.no_grad():
        m.W_prime.zero_()
    m.W_prime.requires_grad_(False)
    groups = [g for g in m.optimizer.param_groups if any(p is m.W_prime for p in g["params"])]
    assert len(groups) == 1
    others = [p for p in groups[0]["params"] if p is not m.W_prime]
    assert all(p is m.h0 for p in others)  # W' group shares only h0, so scaling its lr touches nothing else
    seq = torch.randn(8, 6, 6)
    for _ in range(3):
        m.fit_subseries(seq)
    assert torch.count_nonzero(m.W_prime) == 0


def test_gated_memory_off_output_is_independent_of_history():
    torch.manual_seed(0)
    RTGatedVarianceGaussianRBM.memory = False
    try:
        m = RTGatedVarianceGaussianRBM(n_visible=5, n_hidden=4)
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0, 0.5)
        v = torch.randn(3, 5)
        h1, c1 = torch.rand(3, 4), torch.randn(3, 4)
        h2, c2 = torch.rand(3, 4), torch.randn(3, 4)
        r1, _ = m.gate_step(v, h1, c1)
        r2, _ = m.gate_step(v, h2, c2)
        assert torch.allclose(r1, r2)
    finally:
        RTGatedVarianceGaussianRBM.memory = True
