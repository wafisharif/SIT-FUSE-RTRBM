"""Shared helpers for the 'usefulness in SIT-FUSE' exploration (notes/EXPLORATION_usefulness.md).
Loads the already-trained round-1 models (seeds 1-10, fixed hyperparameters, no retuning) and the matching splits, and provides scoring helpers."""
import os, sys, glob, json
import numpy as np, torch, torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO)
for p in (REPO, f"{REPO}/experiments/signfix_rerun"): sys.path.insert(0, p)
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V
from sit_fuse_rtrbm.temporal.rt_gated_variance_gaussian_rbm import RTGatedVarianceGaussianRBM as GV
import baselines_lib as BL
T = 20; NV = 80
RBM_MODELS = ("canon", "w0", "canon_wp1", "gated")
BASE_MODELS = ("pca_frame", "pca_win", "mlp_ae", "gru_ae", "gru_pred")


def split(seed):
    files = sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy")); np.random.seed(seed); idx = np.random.permutation(len(files))
    ntr, nv = int(.7 * len(files)), int(.85 * len(files))
    return [files[i] for i in idx[:ntr]], [files[i] for i in idx[ntr:nv]], [files[i] for i in idx[nv:]]


def windows(seed):
    """Returns dict with standardised windows tr/va/te (episode-ordered, stride 1), per-window episode id and phase."""
    trf, vaf, tef = split(seed); sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in trf]
    def win(d):
        n = d.shape[0] - T + 1; return np.stack([d[i:i + T] for i in range(n)]).astype(np.float32)
    out = {}
    for k, fs in (("tr", trf), ("va", vaf), ("te", tef)):
        ws = [win(sc.transform(np.load(f).astype(np.float32))) for f in fs]
        out[k] = np.concatenate(ws); out[k + "_ep"] = np.concatenate([np.full(len(w), i) for i, w in enumerate(ws)])
        out[k + "_phase"] = np.concatenate([np.linspace(0, 1, len(w)) for w in ws])
    return out


def load_rbm(name, seed):
    m = torch.load(f"experiments/signfix_rerun/seeds/{name}_s{seed}/m.pt", weights_only=False); m.eval(); return m


def load_baseline(name, seed, trw):
    if name in BL.LINEAR: return BL.LINEAR[name](NV, T).fit(trw)
    net = BL.TORCH[name](NV, T); ck = torch.load(f"experiments/signfix_rerun/baselines/real/{name}_s{seed}/ck.pt", weights_only=False); net.load_state_dict(ck["net"]); net.eval()
    return BL.TorchWrap(net)


# ---------- RBM scoring ----------
def rbm_steps(m, x):
    """Runs the posterior filter over x (N,T,NV). Returns dict of per-timestep arrays (N,T): free energy F(v_t|h_{t-1}), prior-prediction error,
    posterior reconstruction error (all squared errors summed over channels)."""
    N, Tt, _ = x.shape; xt = torch.as_tensor(x); fe, pe, re = [], [], []
    with torch.no_grad():
        h_prev = m.h0.unsqueeze(0).expand(N, -1)
        for t in range(Tt):
            v = xt[:, t, :]
            if isinstance(m, V) and not isinstance(m, GV):
                fe.append(m.energy(v, h_prev))
                prior = torch.sigmoid(F.linear(h_prev, m.W_prime, m.b)); pe.append(((v - F.linear(prior, m.W, m.a)) ** 2).sum(1))
                probs, _ = m.hidden_sampling(v, h_prev); re.append(((v - F.linear(probs, m.W, m.a)) ** 2).sum(1)); h_prev = probs
            else:
                raise NotImplementedError
    return {k: torch.stack(v, 1).numpy() for k, v in (("fe", fe), ("pe", pe), ("re", re))}


def auroc(neg, pos):
    """P(score_pos > score_neg) via rank statistic (ties handled)."""
    from scipy.stats import rankdata
    s = np.concatenate([neg, pos]); r = rankdata(s); n1, n2 = len(neg), len(pos)
    return float((r[n1:].sum() - n2 * (n2 + 1) / 2) / (n1 * n2))


# ---------- embedders (frozen; numpy windows -> (N,64) or (N,d)) ----------
def embedder(name, seed, trw):
    """Returns f(windows)->embedding for RBM variants, learned baselines and controls (untrained_rbm, rand_sig, rawmean, rawabs)."""
    if name in RBM_MODELS:
        m = load_rbm(name, seed)
        def f(w):
            with torch.no_grad(): return torch.cat([m.forward(torch.as_tensor(w[s:s + 1024])).mean(1) for s in range(0, len(w), 1024)]).numpy()
        return f
    if name in BASE_MODELS: return load_baseline(name, seed, trw).embed
    if name == "untrained_rbm":
        torch.manual_seed(seed); m = V(n_visible=NV, n_hidden=64, learning_rate=0.01); m.eval()
        def f(w):
            with torch.no_grad(): return torch.cat([m.forward(torch.as_tensor(w[s:s + 1024])).mean(1) for s in range(0, len(w), 1024)]).numpy()
        return f
    if name == "rand_sig":
        g = np.random.default_rng(seed); Wr = (g.normal(0, 1, (NV, 64)) / np.sqrt(NV)).astype(np.float32); br = g.normal(0, 1, 64).astype(np.float32)
        return lambda w: (1 / (1 + np.exp(-(w @ Wr + br)))).mean(1)
    if name == "rawmean": return lambda w: w.mean(1)
    if name == "rawabs": return lambda w: np.concatenate([np.abs(w).mean(1), (w ** 2).mean(1)], 1)
    raise ValueError(name)


def target_battery(w, ph):
    """13 targets from standardised windows (N,T,80). Channels: 0-19 qpos, 20-39 qvel, 40-42 tip, 43-45 reach, 46-79 act."""
    q, v, tip, rch, act = w[:, :, 0:20], w[:, :, 20:40], w[:, :, 40:43], w[:, :, 43:46], w[:, :, 46:80]
    mag = {"speed": np.abs(v).mean((1, 2)), "kinetic": (v ** 2).mean((1, 2)), "act_level": np.abs(act).mean((1, 2)), "act_energy": (act ** 2).mean((1, 2)),
           "jerk": np.abs(np.diff(v, axis=1)).mean((1, 2)), "pos_range": (q.max(1) - q.min(1)).mean(1), "tip_speed": np.abs(np.diff(tip, axis=1)).mean((1, 2)),
           "reach_abs": np.abs(rch).mean((1, 2))}
    dr = {"phase": ph, "reach_trend": rch[:, -5:].mean((1, 2)) - rch[:, :5].mean((1, 2)), "vel_signed": v.mean((1, 2)), "tip_disp": (tip[:, -1] - tip[:, 0]).mean(1),
          "act_trend": act[:, -5:].mean((1, 2)) - act[:, :5].mean((1, 2))}
    return mag, dr
