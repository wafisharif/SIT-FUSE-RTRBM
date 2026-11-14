"""Order-sensitive synthetic positive control (E1 in notes/PREREGISTRATION_round2.md).

Episode: theta_t = theta_0 + s*OMEGA*t (s in {-1,+1} fixed per episode, balanced), v_t = A [cos theta_t, sin theta_t] + eps_t,
A is 80x2 with rows scaled so each channel's signal has unit variance (var of cos/sin over uniform theta is 1/2 each, so ||a||^2 = 2).
A single frame fixes theta_t but not s; direction needs the order of frames.
"""
import numpy as np

OMEGA = 0.35
NV = 80
N_EP = 100
LEN = 100


def make_dataset(seed, noise):
    """Returns (episodes list of (LEN,NV) float32, direction (N_EP,), theta (N_EP, LEN))."""
    rs = np.random.RandomState(10_000 + seed)
    A = rs.randn(NV, 2)
    A = A / np.linalg.norm(A, axis=1, keepdims=True) * np.sqrt(2.0)
    s = np.array([1.0, -1.0] * (N_EP // 2))
    s = s[rs.permutation(N_EP)]
    th0 = rs.uniform(0, 2 * np.pi, N_EP)
    t = np.arange(LEN)
    theta = th0[:, None] + s[:, None] * OMEGA * t[None, :]
    sig = np.stack([np.cos(theta), np.sin(theta)], axis=-1) @ A.T  # (N_EP, LEN, NV)
    obs = sig + noise * rs.randn(*sig.shape)
    return [obs[i].astype(np.float32) for i in range(N_EP)], s, theta
