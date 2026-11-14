"""AUDIT T1: is the RTRBM (Bernoulli) training gradient the right one?

Tiny model (nv=3, nh=3, T=4) so everything is enumerable.
(a) EXACT-ML gradient: autograd of sum_t log p(v_t | h_{t-1}(theta)), p computed by enumerating all 2^nv visibles, h_t = sigmoid(W^T v_t + W' h_{t-1} + b)  (Sutskever 2008).
(b) "exact-negative surrogate": the same surrogate the code uses (F(v_t; h_{t-1}) - E_{v~p(.|h_{t-1})} F(v; h_{t-1})), using the CLASS's own energy() and
    hidden_sampling(), negative expectation computed exactly by enumeration. Must equal (a) -> proves energy()/hidden_sampling()/BPTT wiring correct.
(c) the code path fit_subseries (CD-1, sampled), gradients captured instead of stepping, averaged over many draws, versus the exact expectation of the CD-1 gradient.
"""
import sys, itertools, torch, numpy as np
sys.path.insert(0, "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/src")
from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
NV, NH, T = 3, 3, 4
m = RTRBM(n_visible=NV, n_hidden=NH, learning_rate=0.1)
with torch.no_grad():
    m.W.copy_(torch.randn(NV, NH) * 0.7); m.a.copy_(torch.randn(NV) * 0.5); m.b.copy_(torch.randn(NH) * 0.5)
    m.W_prime.copy_(torch.randn(NH, NH) * 0.7); m.h0.copy_(torch.rand(NH))
m = m.double()
ALL = torch.tensor(list(itertools.product([0., 1.], repeat=NV)), dtype=torch.float64)  # (2^nv, nv)
seq = torch.bernoulli(torch.full((1, T, NV), 0.5, dtype=torch.float64))
params = [m.W, m.a, m.b, m.W_prime, m.h0]


def grads(loss):
    for p in params: p.grad = None
    loss.backward()
    return [p.grad.clone() for p in params]


def hnext(v_t, h_prev):  # exactly the code's recurrence (mean-field probs)
    return m.hidden_sampling(v_t, h_prev)[0]


# (a) exact maximum likelihood
h_prev = m.h0.unsqueeze(0); ll = 0.0
for t in range(T):
    v_t = seq[:, t, :]
    F_all = m.energy(ALL, h_prev.expand(len(ALL), -1))  # free energies of all visibles given h_prev
    logZ = torch.logsumexp(-F_all, 0)
    ll = ll + (-m.energy(v_t, h_prev)[0] - logZ)
    h_prev = hnext(v_t, h_prev)
g_ml = grads(-ll)  # minimise negative loglik

# (b) code's surrogate with exact negative expectation
h_prev = m.h0.unsqueeze(0); cost = 0.0
for t in range(T):
    v_t = seq[:, t, :]
    F_all = m.energy(ALL, h_prev.expand(len(ALL), -1)); w = torch.softmax(-F_all, 0).detach()
    cost = cost + m.energy(v_t, h_prev)[0] - (w * F_all).sum()
    h_prev = hnext(v_t, h_prev)
g_sur = grads(cost)
print("(b) surrogate(exact neg) vs exact ML, max abs diff per param:", [f"{(x - y).abs().max().item():.2e}" for x, y in zip(g_ml, g_sur)])

# (c) expected CD-1 gradient (exact expectation) vs sampled code path
# exact CD-1 negative distribution at step t: h~p(h|v_t,h_prev); v'~p(v|h)
def cd1_expected():
    h_prev = m.h0.unsqueeze(0); cost = 0.0
    Hs = torch.tensor(list(itertools.product([0., 1.], repeat=NH)), dtype=torch.float64)
    for t in range(T):
        v_t = seq[:, t, :]
        ph = hnext(v_t, h_prev)[0].detach()  # p(h=1|v_t,h_prev)
        wH = torch.prod(torch.where(Hs > 0, ph, 1 - ph), 1)  # (2^nh)
        pv = torch.sigmoid(Hs @ m.W.t() + m.a).detach()  # p(v=1|h) for each h: (2^nh, nv)
        wV = torch.prod(torch.where(ALL.unsqueeze(0) > 0, pv.unsqueeze(1), 1 - pv.unsqueeze(1)), 2)  # (2^nh, 2^nv)
        pneg = (wH.unsqueeze(1) * wV).sum(0)  # prob of each negative visible config
        F_all = m.energy(ALL, h_prev.expand(len(ALL), -1))
        cost = cost + m.energy(v_t, h_prev)[0] - (pneg * F_all).sum()
        h_prev = hnext(v_t, h_prev)
    return grads(cost)
g_cd_exp = cd1_expected()

m.grad_clip_norm = None
acc = [torch.zeros_like(p) for p in params]; N = 40000
for _ in range(N):
    for p in params: p.grad = None
    # replicate fit_subseries without optimizer step
    h_prev = m.h0.unsqueeze(0).expand(1, -1); total = 0.0
    for t in range(T):
        v_t = seq[:, t, :]
        _, _, _, _, vis = m.gibbs_sampling(v_t, h_prev); vis = vis.detach()
        total = total + torch.mean(m.energy(v_t, h_prev)) - torch.mean(m.energy(vis, h_prev))
        h_prev, _ = m.hidden_sampling(v_t, h_prev)
    total.backward()
    for a_, p in zip(acc, params): a_ += p.grad / N
print("(c) mean sampled CD-1 grad vs exact CD-1 expectation (mean±; MC err ~ 1/sqrt(N)):")
for nm, x, y in zip(["W", "a", "b", "W'", "h0"], acc, g_cd_exp):
    print(f"   {nm:3s} max|diff|={(x - y).abs().max().item():.4f}   max|grad|={y.abs().max().item():.4f}")
cs = [torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item() for x, y in zip(acc, g_cd_exp)]
print("   cosine(sampled-mean, exact CD-1):", [f"{c:.4f}" for c in cs])
print("   cosine(CD-1 exact, ML exact):", [f"{torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item():.3f}" for x, y in zip(g_cd_exp, g_ml)])
