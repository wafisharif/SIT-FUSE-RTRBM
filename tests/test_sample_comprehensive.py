"""Comprehensive verification of sample() across RTRBM, RTGaussianRBM, RTVarianceGaussianRBM, RTDBN: shape, statistical correctness, and non-degeneracy."""
import numpy as np
import torch
import logging
logging.disable(logging.CRITICAL)

torch.manual_seed(0)
np.random.seed(0)


def test_rtrbm_shape_and_binary():
    from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
    model = RTRBM(n_visible=8, n_hidden=6)
    s = model.sample(n_samples=5, n_steps=12, gibbs_steps=20)
    assert s.shape == (5, 12, 8)
    assert torch.all((s == 0) | (s == 1))
    print("RTRBM: shape + binary values: PASS")


def test_rtgaussian_shape_and_continuous():
    from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
    model = RTGaussianRBM(n_visible=8, n_hidden=6, normalize=False, input_normalize=False)
    s = model.sample(n_samples=5, n_steps=12, gibbs_steps=20)
    assert s.shape == (5, 12, 8)
    # continuous visible units: values should NOT collapse to {0,1} only
    frac_binary = ((s == 0) | (s == 1)).float().mean().item()
    assert frac_binary < 0.5, f"Gaussian sample looks binary ({frac_binary:.2f} at 0/1) -- wrong visible_sampling used"
    print(f"RTGaussianRBM: shape + continuous values (frac at exactly 0/1={frac_binary:.3f}): PASS")


def test_rtvariance_shape_and_continuous():
    from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
    model = RTVarianceGaussianRBM(n_visible=8, n_hidden=6)
    s = model.sample(n_samples=5, n_steps=12, gibbs_steps=20)
    assert s.shape == (5, 12, 8)
    frac_binary = ((s == 0) | (s == 1)).float().mean().item()
    assert frac_binary < 0.5
    print(f"RTVarianceGaussianRBM: shape + continuous values (frac at exactly 0/1={frac_binary:.3f}): PASS")


def test_rtvariance_respects_learned_sigma():
    """Generated variance across n_samples should track a forced high/low sigma split, confirming sample() uses the noisy draw, not the mean."""
    from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
    model = RTVarianceGaussianRBM(n_visible=6, n_hidden=4)
    with torch.no_grad():
        model.sigma.copy_(torch.tensor([0.05, 0.05, 0.05, 3.0, 3.0, 3.0]))
    s = model.sample(n_samples=300, n_steps=1, gibbs_steps=30)  # (300, 1, 6)
    per_feature_std = s[:, 0, :].std(dim=0)
    low_sigma_std = per_feature_std[:3].mean().item()
    high_sigma_std = per_feature_std[3:].mean().item()
    print(f"RTVarianceGaussianRBM: per-feature sample std, low-sigma features={low_sigma_std:.3f}, "
          f"high-sigma features={high_sigma_std:.3f}")
    assert high_sigma_std > low_sigma_std, (
        "Generated variance does not track learned sigma -- sample() may be using "
        "the deterministic mean instead of the actual noisy draw (the tuple-order risk)."
    )
    print("RTVarianceGaussianRBM: generated variance tracks learned sigma: PASS")


def test_rtgaussian_sample_is_not_degenerate_constant():
    """Regression check: repeated calls/timesteps must not collapse to a frozen deterministic trajectory (the old sample() bug)."""
    from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
    model = RTGaussianRBM(n_visible=6, n_hidden=4, normalize=False, input_normalize=False)
    s1 = model.sample(n_samples=3, n_steps=8, gibbs_steps=20)
    s2 = model.sample(n_samples=3, n_steps=8, gibbs_steps=20)
    assert not torch.allclose(s1, s2), "Two calls produced identical output -- sample() is deterministic (old bug)"
    within_call_std = s1[0].std(dim=0).mean().item()
    assert within_call_std > 1e-4, "Trajectory is nearly constant across time -- likely degenerate"
    print(f"RTGaussianRBM: not degenerate/deterministic (within-seq std={within_call_std:.4f}): PASS")


def test_gibbs_steps_actually_matters():
    """1 vs 200 gibbs_steps should produce measurably different output distributions, confirming it isn't a dead parameter."""
    from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
    torch.manual_seed(1)
    model = RTRBM(n_visible=10, n_hidden=8)
    # Give the model a non-trivial bias structure so short vs long chains
    # can plausibly differ (a freshly initialized model with tiny random
    # weights has almost no structure to reveal, which would make this a
    # weak test).
    with torch.no_grad():
        model.a.copy_(torch.linspace(-3, 3, 10))

    torch.manual_seed(2)
    s_short = model.sample(n_samples=500, n_steps=1, gibbs_steps=1)
    torch.manual_seed(2)
    s_long = model.sample(n_samples=500, n_steps=1, gibbs_steps=200)

    mean_short = s_short[:, 0, :].mean(dim=0)
    mean_long = s_long[:, 0, :].mean(dim=0)
    diff = (mean_short - mean_long).abs().mean().item()
    print(f"RTRBM: mean abs diff in per-feature activation rate, gibbs_steps=1 vs 200: {diff:.4f}")
    assert diff > 1e-3, "gibbs_steps had no measurable effect -- parameter may be a no-op"
    print("RTRBM: gibbs_steps measurably changes the sampled distribution: PASS")


def test_rtdbn_sample_delegates():
    from sit_fuse_rtrbm.temporal.rtdbn import RTDBN
    model = RTDBN(model=("variance_gaussian",), n_visible=6, n_hidden=(4,))
    s = model.sample(n_samples=3, n_steps=5, gibbs_steps=10)
    assert s.shape == (3, 5, 6)
    print("RTDBN: sample() delegates correctly to single RTRBM layer: PASS")


def test_trained_model_samples_resemble_training_structure():
    """End-to-end check: a tiny RTRBM trained on a structured synthetic sequence should reproduce that structure in sample(), not just the right shape."""
    from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
    from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset

    torch.manual_seed(3)
    np.random.seed(3)

    n_visible = 6
    seq_len = 6
    n_seqs = 200
    # Structured data: first half of features are always ON in even
    # timesteps / OFF in odd timesteps; second half is the reverse.
    data = np.zeros((n_seqs, seq_len, n_visible), dtype=np.float32)
    for t in range(seq_len):
        if t % 2 == 0:
            data[:, t, :3] = 1.0
        else:
            data[:, t, 3:] = 1.0
    # small noise so it's not a trivial deterministic memorization test
    flip_mask = np.random.rand(*data.shape) < 0.03
    data[flip_mask] = 1.0 - data[flip_mask]

    ds = SFTemporalDataset()
    ds.data_full = data
    ds.targets_full = np.zeros((n_seqs, 2))
    ds.transform = None
    ds.seq_len = seq_len

    model = RTRBM(n_visible=n_visible, n_hidden=12, learning_rate=0.05)
    model.fit(ds, batch_size=32, epochs=40)

    samples = model.sample(n_samples=100, n_steps=seq_len, gibbs_steps=50)
    # Check: at even timesteps, features [0:3] should be ON more often
    # than features [3:6], and vice versa at odd timesteps -- the learned
    # alternating structure, not noise.
    even_first_half = samples[:, 0::2, :3].mean().item()
    even_second_half = samples[:, 0::2, 3:].mean().item()
    odd_first_half = samples[:, 1::2, :3].mean().item()
    odd_second_half = samples[:, 1::2, 3:].mean().item()
    print(f"Trained RTRBM sample() stats: even-t first-half ON rate={even_first_half:.2f} "
          f"(expect high), even-t second-half ON rate={even_second_half:.2f} (expect low)")
    print(f"                              odd-t first-half ON rate={odd_first_half:.2f} (expect low), "
          f"odd-t second-half ON rate={odd_second_half:.2f} (expect high)")
    assert even_first_half > even_second_half, "sample() did not learn the even-timestep pattern"
    assert odd_second_half > odd_first_half, "sample() did not learn the odd-timestep pattern"
    print("RTRBM: trained-model sample() reproduces learned temporal structure: PASS")


if __name__ == "__main__":
    test_rtrbm_shape_and_binary()
    test_rtgaussian_shape_and_continuous()
    test_rtvariance_shape_and_continuous()
    test_rtvariance_respects_learned_sigma()
    test_rtgaussian_sample_is_not_degenerate_constant()
    test_gibbs_steps_actually_matters()
    test_rtdbn_sample_delegates()
    test_trained_model_samples_resemble_training_structure()
    print("\nAll comprehensive sample() tests passed.")
