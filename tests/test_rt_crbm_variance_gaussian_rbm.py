from sit_fuse_rtrbm.temporal.rt_crbm_variance_gaussian_rbm import RTCRBMVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rtdbn import RTDBN, RT_MODELS
import torch
import numpy as np
import logging
logging.disable(logging.CRITICAL)


def test_registered_in_rtdbn():
    assert "crbm_variance_gaussian" in RT_MODELS
    assert RT_MODELS["crbm_variance_gaussian"] is RTCRBMVarianceGaussianRBM
    print("RTCRBMVarianceGaussianRBM registered in RTDBN.RT_MODELS: PASS")


def test_B_initialized_correctly():
    model = RTCRBMVarianceGaussianRBM(n_visible=8, n_hidden=6, order=3)
    assert model.B.shape == (3 * 8, 6)
    print("B shape correct for order=3: PASS")


def test_history_window_zero_padding():
    model = RTCRBMVarianceGaussianRBM(n_visible=4, n_hidden=3, order=3)
    seq = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)

    # t=0: fully zero-padded (no real history yet)
    w0 = model._history_window(seq, 0)
    assert torch.all(w0 == 0), "t=0 history should be all zeros"

    # t=1: 2 zero frames + 1 real frame
    w1 = model._history_window(seq, 1)
    assert w1.shape == (2, 3 * 4)
    real_part = w1[:, 2 * 4:]
    assert torch.allclose(real_part, seq[:, 0, :]), "t=1 history's real part should be frame 0"
    assert torch.all(w1[:, : 2 * 4] == 0), "t=1 history's padded part should be zero"

    # t=4 (>= order=3): fully real, frames 1,2,3
    w4 = model._history_window(seq, 4)
    expected = seq[:, 1:4, :].reshape(2, 3 * 4)
    assert torch.allclose(w4, expected), "t=4 history should be frames [1,2,3], no padding"
    print("_history_window: zero-padding and windowing correct: PASS")


def test_dynamic_hidden_bias_shape_and_sensitivity():
    model = RTCRBMVarianceGaussianRBM(n_visible=8, n_hidden=6, order=3)
    v_hist_a = torch.zeros(4, 3 * 8)
    v_hist_b = torch.randn(4, 3 * 8) * 5
    b_hat_a = model.dynamic_hidden_bias(v_hist_a)
    b_hat_b = model.dynamic_hidden_bias(v_hist_b)
    assert b_hat_a.shape == (4, 6)
    assert not torch.allclose(b_hat_a, b_hat_b), "dynamic hidden bias insensitive to history"
    print("dynamic_hidden_bias: correct shape and history-sensitive: PASS")


def test_hidden_sampling_uses_history():
    model = RTCRBMVarianceGaussianRBM(n_visible=8, n_hidden=6, order=3)
    v = torch.rand(4, 8)
    hist_a = torch.zeros(4, 3 * 8)
    hist_b = torch.randn(4, 3 * 8) * 5
    probs_a, _ = model.hidden_sampling(v, hist_a)
    probs_b, _ = model.hidden_sampling(v, hist_b)
    assert not torch.allclose(probs_a, probs_b), "hidden_sampling insensitive to history window"
    print("hidden_sampling: sensitive to history window: PASS")


def test_energy_shape_and_uses_history():
    model = RTCRBMVarianceGaussianRBM(n_visible=8, n_hidden=6, order=3)
    v = torch.rand(4, 8)
    hist_a = torch.zeros(4, 3 * 8)
    hist_b = torch.randn(4, 3 * 8) * 5
    e_a = model.energy(v, hist_a)
    e_b = model.energy(v, hist_b)
    assert e_a.shape == (4,)
    assert not torch.allclose(e_a, e_b), "energy() insensitive to history window"
    print("energy(): correct shape and sensitive to history: PASS")


def test_trains_without_nan_and_reduces_mse():
    from torch.utils.data import Dataset

    class _SimpleSeqDataset(Dataset):
        def __init__(self, data):
            self.data = torch.as_tensor(data, dtype=torch.float32)

        def __len__(self):
            return self.data.shape[0]

        def __getitem__(self, idx):
            return self.data[idx], 0

    torch.manual_seed(3)
    np.random.seed(3)

    n_visible = 6
    seq_len = 10
    n_seqs = 200
    data = np.zeros((n_seqs, seq_len, n_visible), dtype=np.float32)
    for t in range(seq_len):
        if t % 2 == 0:
            data[:, t, :3] = 1.0
        else:
            data[:, t, 3:] = 1.0
    flip_mask = np.random.rand(*data.shape) < 0.03
    data[flip_mask] = 1.0 - data[flip_mask]

    ds = _SimpleSeqDataset(data)

    model = RTCRBMVarianceGaussianRBM(n_visible=n_visible, n_hidden=12, learning_rate=0.01, order=3)
    mse_first = model.fit(ds, batch_size=32, epochs=1)
    mse_last = model.fit(ds, batch_size=32, epochs=20)

    assert torch.isfinite(mse_last), "Training produced non-finite MSE"
    assert mse_last < mse_first, "MSE did not decrease with more training"
    print(f"trains without NaN, MSE {mse_first.item():.4f} -> {mse_last.item():.4f}: PASS")


def test_rtdbn_with_crbm_layer_end_to_end():
    from torch.utils.data import Dataset

    class _SimpleSeqDataset(Dataset):
        def __init__(self, data):
            self.data = torch.as_tensor(data, dtype=torch.float32)

        def __len__(self):
            return self.data.shape[0]

        def __getitem__(self, idx):
            return self.data[idx], 0

    torch.manual_seed(0)
    np.random.seed(0)
    data = np.random.randn(20, 8, 6).astype(np.float32)
    ds = _SimpleSeqDataset(data)

    model = RTDBN(
        model=("crbm_variance_gaussian",),
        n_visible=6,
        n_hidden=(4,),
        steps=(1,),
        learning_rate=(0.001,),
        momentum=(0.0,),
        decay=(0.0,),
        temperature=(1.0,),
        n_clusters=3,
    )
    model.fit(ds, batch_size=8, epochs=(2,), warmup_epochs=(1,))
    embeddings, assignments = model.get_cluster_assignments(ds, batch_size=8)
    assert embeddings.shape == (20, 4)
    assert assignments.shape == (20,)
    print("RTDBN with crbm_variance_gaussian layer: fit + get_cluster_assignments end-to-end: PASS")


def test_sample_generates_plausible_shape():
    model = RTCRBMVarianceGaussianRBM(n_visible=6, n_hidden=4, order=3)
    s = model.sample(n_samples=5, n_steps=12, gibbs_steps=15)
    assert s.shape == (5, 12, 6)
    assert torch.isfinite(s).all()
    print("sample(): correct shape, finite output: PASS")


if __name__ == "__main__":
    test_registered_in_rtdbn()
    test_B_initialized_correctly()
    test_history_window_zero_padding()
    test_dynamic_hidden_bias_shape_and_sensitivity()
    test_hidden_sampling_uses_history()
    test_energy_shape_and_uses_history()
    test_trains_without_nan_and_reduces_mse()
    test_rtdbn_with_crbm_layer_end_to_end()
    test_sample_generates_plausible_shape()
    print("\nAll CRBM-variant tests passed.")
