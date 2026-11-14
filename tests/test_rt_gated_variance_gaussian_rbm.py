from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_gated_variance_gaussian_rbm import RTGatedVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rtdbn import RTDBN, RT_MODELS
import torch
import numpy as np
import logging
logging.disable(logging.CRITICAL)


def test_registered_in_rtdbn():
    assert "gated_variance_gaussian" in RT_MODELS
    assert RT_MODELS["gated_variance_gaussian"] is RTGatedVarianceGaussianRBM
    print("RTGatedVarianceGaussianRBM registered in RTDBN.RT_MODELS: PASS")


def test_c0_initialized_correctly():
    model = RTGatedVarianceGaussianRBM(n_visible=8, n_hidden=6)
    assert model.c0.shape == (6,), f"Wrong c0 shape: {model.c0.shape}"
    assert torch.all(model.c0 == 0.0), "c0 not initialized to zeros"
    print("c0 initialized to zeros, shape (n_hidden,): PASS")


def test_gate_step_shapes():
    model = RTGatedVarianceGaussianRBM(n_visible=8, n_hidden=6)
    v = torch.randn(4, 8)
    h_prev = model.h0.unsqueeze(0).expand(4, -1)
    c_prev = model.c0.unsqueeze(0).expand(4, -1)
    recurrent_bias, c_t = model.gate_step(v, h_prev, c_prev)
    assert recurrent_bias.shape == (4, 6)
    assert c_t.shape == (4, 6)
    print("gate_step: correct output shapes: PASS")


def test_gate_step_bounded():
    """recurrent_bias = o_t * tanh(c_t), both sigmoid/tanh outputs, so must be in (-1, 1)."""
    model = RTGatedVarianceGaussianRBM(n_visible=8, n_hidden=6)
    v = torch.randn(20, 8) * 5
    h_prev = torch.rand(20, 6)
    c_prev = torch.rand(20, 6) * 3
    recurrent_bias, c_t = model.gate_step(v, h_prev, c_prev)
    assert torch.all(recurrent_bias.abs() <= 1.0 + 1e-5), "recurrent_bias outside (-1,1) -- gate math likely wrong"
    print("gate_step: recurrent_bias correctly bounded in (-1,1): PASS")


def test_hidden_sampling_differs_from_ungated():
    model = RTGatedVarianceGaussianRBM(n_visible=8, n_hidden=6)
    plain = RTVarianceGaussianRBM(n_visible=8, n_hidden=6)
    v = torch.rand(4, 8)
    h_prev = torch.rand(4, 6)
    c_prev = torch.rand(4, 6)
    h_gated, _, _ = model.hidden_sampling(v, h_prev, c_prev)
    h_plain, _ = plain.hidden_sampling(v, h_prev)
    assert not torch.allclose(h_gated, h_plain), "Gated hidden_sampling identical to plain -- gate not wired in"
    print("hidden_sampling: gated recurrence differs from plain W' recurrence: PASS")


def test_energy_shape_and_uses_gate():
    model = RTGatedVarianceGaussianRBM(n_visible=8, n_hidden=6)
    v = torch.rand(4, 8)
    h_prev = torch.rand(4, 6)
    c_prev_a = torch.zeros(4, 6)
    c_prev_b = torch.ones(4, 6) * 2.0
    e_a = model.energy(v, h_prev, c_prev_a)
    e_b = model.energy(v, h_prev, c_prev_b)
    assert e_a.shape == (4,)
    assert not torch.allclose(e_a, e_b), "energy() insensitive to c_prev -- gate not affecting energy"
    print("energy(): correct shape and sensitive to cell state: PASS")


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
    seq_len = 6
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

    model = RTGatedVarianceGaussianRBM(n_visible=n_visible, n_hidden=12, learning_rate=0.01)
    mse_first = model.fit(ds, batch_size=32, epochs=1)
    mse_last = model.fit(ds, batch_size=32, epochs=20)

    assert torch.isfinite(mse_last), "Training produced non-finite MSE"
    assert mse_last < mse_first, "MSE did not decrease with more training"
    print(f"trains without NaN, MSE {mse_first.item():.4f} -> {mse_last.item():.4f}: PASS")


def test_rtdbn_with_gated_layer_end_to_end():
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
    data = np.random.randn(20, 5, 6).astype(np.float32)
    ds = _SimpleSeqDataset(data)

    model = RTDBN(
        model=("gated_variance_gaussian",),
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
    print("RTDBN with gated_variance_gaussian layer: fit + get_cluster_assignments end-to-end: PASS")


if __name__ == "__main__":
    test_registered_in_rtdbn()
    test_c0_initialized_correctly()
    test_gate_step_shapes()
    test_gate_step_bounded()
    test_hidden_sampling_differs_from_ungated()
    test_energy_shape_and_uses_gate()
    test_trains_without_nan_and_reduces_mse()
    test_rtdbn_with_gated_layer_end_to_end()
    print("\nAll gated-model tests passed.")
