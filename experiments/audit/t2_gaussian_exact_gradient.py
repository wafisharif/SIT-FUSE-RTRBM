"""AUDIT T2: same exactness test for RTVarianceGaussianRBM (the model used in every real experiment).
Joint energy (Cho et al. 2011, learned variance), c_t = b + W' h_{t-1}:
    E(v,h) = sum_i (v_i-a_i)^2/(2 s_i^2) - sum_i v_i (W h)_i / s_i^2 - c_t.h
(i)  check class.energy(v,h_prev) == -log sum_h exp(-E(v,h))   (free energy)  [brute-force enumeration of h]
(ii) check class conditionals: sigmoid(W^T v/s^2 + c) == p(h|v) from E; N(a+Wh, s^2) == p(v|h) from E (via grad of E in v).
(iii) exact-ML gradient (closed-form Z by enumerating h) vs the code's surrogate with (almost) exact negative samples (huge M exact draws from the model's marginal p(v|h_prev)).
(iv) CD-1 code path (fit_subseries logic, huge duplicated batch) vs an independently-written CD-1 expectation.
"""
import sys, itertools, math, torch
sys.path.insert(0, "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/src")
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V
torch.set_default_dtype(torch.float64); torch.manual_seed(1)
NV, NH, T = 4, 4, 4
m = V(n_visible=NV, n_hidden=NH, learning_rate=0.1).double(); torch.set_default_dtype(torch.float64)
with torch.no_grad():
    m.W.copy_(torch.randn(NV, NH) * 0.6); m.a.copy_(torch.randn(NV) * 0.4); m.b.copy_(torch.randn(NH) * 0.4)
    m.W_prime.copy_(torch.randn(NH, NH) * 0.6); m.h0.copy_(torch.rand(NH)); m.sigma.copy_(0.6 + torch.rand(NV))
H = torch.tensor(list(itertools.product([0., 1.], repeat=NH)), dtype=torch.float64)  # (2^nh, nh)
params = [m.W, m.a, m.b, m.W_prime, m.h0, m.sigma]; names = ["W", "a", "b", "W'", "h0", "sigma"]
seq = torch.randn(1, T, NV)


def E_joint(v, h, hp):  # v (n,nv), h (n,nh), hp (n,nh)
    s2 = m.sigma ** 2
    c = m.b + hp @ m.W_prime.t()
    return (((v - m.a) ** 2) / (2 * s2)).sum(1) - ((v / s2) * (h @ m.W.t())).sum(1) - (c * h).sum(1)


# (i) free energy
hp = torch.rand(1, NH); v = torch.randn(1, NV)
Fb = -torch.logsumexp(-E_joint(v.expand(len(H), -1), H, hp.expand(len(H), -1)), 0)
print(f"(i) class.energy vs brute-force free energy: {m.energy(v, hp).item():.10f} vs {Fb.item():.10f}  diff={abs(m.energy(v, hp).item() - Fb.item()):.2e}")

# (ii) conditionals
vv = v.clone().requires_grad_(True)
ph_class = m.hidden_sampling(v, hp)[0][0]
logits = -(E_joint(v.expand(len(H), -1), H, hp.expand(len(H), -1)))
joint_p = torch.softmax(logits, 0)
ph_true = (joint_p.unsqueeze(1) * H).sum(0)
print("(ii-a) p(h=1|v): class vs from joint energy, max diff:", f"{(ph_class - ph_true).abs().max().item():.2e}")
h1 = torch.bernoulli(torch.full((1, NH), 0.5))
vv = torch.randn(1, NV, requires_grad=True)
E = E_joint(vv, h1, hp); g, = torch.autograd.grad(E.sum(), vv)  # E is quadratic in v: precision = 1/s^2; mean = v - g*s^2
mean_true = (vv - g * m.sigma ** 2).detach(); mean_class = m.visible_sampling(h1)[1].detach()
print("(ii-b) mean of p(v|h): class vs from joint energy, max diff:", f"{(mean_class - mean_true).abs().max().item():.2e}", "; implied var = sigma^2 by construction of E (class samples N(mean, sigma)).")
s_samples = m.visible_sampling(h1.expand(200000, -1))[0]
print("       empirical std of visible_sampling:", [f"{x:.3f}" for x in s_samples.std(0).tolist()], " sigma:", [f"{x:.3f}" for x in m.sigma.tolist()])


def grads(loss):
    for p in params: p.grad = None
    loss.backward(); return [p.grad.clone() for p in params]


def log_Z(hp):  # hp (1,nh): log of int exp(-E) dv summed over h  (closed form Gaussian integral, dropping nothing)
    s2 = m.sigma ** 2; c = m.b + hp @ m.W_prime.t()
    Wh = H @ m.W.t()  # (2^nh, nv)
    quad = (((m.a + Wh) ** 2 - m.a ** 2) / (2 * s2)).sum(1)
    return torch.logsumexp(quad + (H @ c.t()).squeeze(1), 0) + 0.5 * torch.log(2 * math.pi * s2).sum()


# (iii) exact ML
h_prev = m.h0.unsqueeze(0); ll = 0.0
for t in range(T):
    v_t = seq[:, t, :]
    ll = ll + (-m.energy(v_t, h_prev)[0] - log_Z(h_prev))
    h_prev = m.hidden_sampling(v_t, h_prev)[0]
g_ml = grads(-ll)


def exact_neg(hp, M):  # M exact draws from p(v | h_prev) (marginal over h)
    s2 = m.sigma ** 2; c = m.b + hp @ m.W_prime.t(); Wh = H @ m.W.t()
    w = torch.softmax((((m.a + Wh) ** 2 - m.a ** 2) / (2 * s2)).sum(1) + (H @ c.t()).squeeze(1), 0).detach()
    idx = torch.multinomial(w, M, replacement=True)
    return (m.a + Wh[idx] + m.sigma * torch.randn(M, NV)).detach()


M = 400000
h_prev = m.h0.unsqueeze(0); cost = 0.0
for t in range(T):
    v_t = seq[:, t, :]
    neg = exact_neg(h_prev.detach(), M)
    cost = cost + m.energy(v_t, h_prev)[0] - m.energy(neg, h_prev.expand(M, -1)).mean()
    h_prev = m.hidden_sampling(v_t, h_prev)[0]
g_sur = grads(cost)
print("(iii) surrogate(exact-negative, M=4e5) vs exact ML gradient:")
for n_, x, y in zip(names, g_sur, g_ml):
    print(f"     {n_:5s} max|diff|={(x - y).abs().max().item():.4f} max|g|={y.abs().max().item():.3f} cos={torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item():.5f}")

# (iv) CD-1 code path vs independent CD-1 expectation. B copies of the same sequence => batch-mean gradient = expected CD-1 gradient.
B = 400000
m.grad_clip_norm = None
sq = seq.expand(B, -1, -1).contiguous()
h_prev = m.h0.unsqueeze(0).expand(B, -1); total = 0.0
for t in range(T):
    v_t = sq[:, t, :]
    _, _, _, _, neg_v = m.gibbs_sampling(v_t, h_prev); neg_v = neg_v.detach()
    total = total + torch.mean(m.energy(v_t, h_prev)) - torch.mean(m.energy(neg_v, h_prev))
    h_prev, _ = m.hidden_sampling(v_t, h_prev)
g_code = grads(total)
h_prev = m.h0.unsqueeze(0); cost = 0.0; s2 = m.sigma ** 2
for t in range(T):  # independent implementation of CD-1 negative particle
    v_t = seq[:, t, :]
    c = (m.b + h_prev @ m.W_prime.t()).detach()
    ph = torch.sigmoid(((v_t / s2) @ m.W + c)).detach()
    h_s = torch.bernoulli(ph.expand(M, -1))
    v_neg = (m.a + h_s @ m.W.t() + m.sigma * torch.randn(M, NV)).detach()
    cost = cost + m.energy(v_t, h_prev)[0] - m.energy(v_neg, h_prev.expand(M, -1)).mean()
    h_prev = m.hidden_sampling(v_t, h_prev)[0]
g_ind = grads(cost)
print("(iv) code CD-1 (batch-mean over 4e5 copies) vs independent CD-1 expectation:")
for n_, x, y in zip(names, g_code, g_ind):
    print(f"     {n_:5s} max|diff|={(x - y).abs().max().item():.4f} max|g|={y.abs().max().item():.3f} cos={torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item():.5f}")
print("     cos(CD-1, ML):", [f"{torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item():.3f}" for x, y in zip(g_ind, g_ml)])
