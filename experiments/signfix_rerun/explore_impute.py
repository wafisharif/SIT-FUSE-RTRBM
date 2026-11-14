"""EXPLORATION D: missing-data imputation (sensor dropout) with RTRBM Gibbs/mean-field imputation vs baselines. env SEEDS. Output explore/impute_s{seed}.json
Cases: chan (25% of channels missing for the whole window), entry (30% iid entries missing), block (frames 8-12 fully missing). Metric: RMSE on the masked entries (standardised units).
RBM imputation: hidden probs from observed dims only, missing = a + W h, iterated 5 times; h_{t-1} is carried by the filtering recursion."""
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
import explore_common as E, round2_common as R2
from sklearn.linear_model import Ridge
os.makedirs("experiments/signfix_rerun/explore", exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1").split(",")]
NIT = 5


def rbm_impute(m, w, obs, nit=NIT):
    """w: (N,T,NV) with arbitrary values at missing entries; obs: bool (N,T,NV). Returns imputed full array (N,T,NV)."""
    N, Tt, nv = w.shape; x = torch.as_tensor(w); o = torch.as_tensor(obs).float(); out = []
    sig2 = (m.sigma ** 2 + 1e-8).detach()
    with torch.no_grad():
        h_prev = m.h0.unsqueeze(0).expand(N, -1)
        for t in range(Tt):
            ot = o[:, t]; vt = x[:, t] * ot
            rec = F.linear(torch.sigmoid(F.linear(h_prev, m.W_prime, m.b)), m.W, m.a)  # start from the prior prediction
            filled = vt + (1 - ot) * rec
            for _ in range(nit):
                act = F.linear(filled / sig2, m.W.t()) + F.linear(h_prev, m.W_prime, m.b)
                hp = torch.sigmoid(act); rec = F.linear(hp, m.W, m.a); filled = vt + (1 - ot) * rec
            out.append(filled.unsqueeze(1)); h_prev = hp
    return torch.cat(out, 1).numpy()


def masks(shape, rng):
    N, Tt, nv = shape; M = {}
    ch = np.ones(shape, bool)
    for i in range(N): ch[i][:, rng.choice(nv, nv // 4, replace=False)] = False
    M["chan"] = ch
    M["entry"] = rng.random(shape) > 0.3
    bl = np.ones(shape, bool); bl[:, 8:13, :] = False; M["block"] = bl
    return M


def gauss_cond(w, obs, mu, C):
    """Frame-wise Gaussian conditional-mean imputation (best linear frame-wise baseline)."""
    N, Tt, nv = w.shape; out = w.copy()
    for i in range(N):
        for t in range(Tt):
            o = obs[i, t]
            if o.all(): continue
            m_ = ~o
            if o.sum() == 0: out[i, t] = mu; continue
            Coo = C[np.ix_(o, o)] + 1e-3 * np.eye(o.sum()); Cmo = C[np.ix_(m_, o)]
            out[i, t, m_] = mu[m_] + Cmo @ np.linalg.solve(Coo, w[i, t, o] - mu[o])
    return out


def gauss_cond_fast(w, obs, mu, C):
    """Same as gauss_cond but groups identical masks (chan: per window; entry: per frame) via per-frame loop only for non-trivial masks."""
    return gauss_cond(w, obs, mu, C)


def interp(w, obs):
    """Per-channel linear interpolation along time over missing entries (constant extrapolation at ends)."""
    N, Tt, nv = w.shape; out = w.copy(); tt = np.arange(Tt)
    for i in range(N):
        for c in range(nv):
            o = obs[i, :, c]
            if o.all(): continue
            out[i, ~o, c] = np.interp(tt[~o], tt[o], w[i, o, c]) if o.any() else 0.0
    return out


def torch_fill(b, w, obs):
    """AE baselines: zero-fill missing (standardised mean) then take reconstruction."""
    return b.recon((w * obs).astype(np.float32))


for seed in SEEDS:
    RES = f"experiments/signfix_rerun/explore/impute_s{seed}.json"
    if os.path.exists(RES): print("ALREADY", seed); continue
    t0 = time.time(); W = E.windows(seed); trw = W["tr"]; rng = np.random.default_rng(2000 + seed)
    te = W["te"][rng.permutation(len(W["te"]))[:400]]
    fr = trw.reshape(-1, E.NV); mu = fr.mean(0); C = np.cov(fr.T)
    rbm = {n: E.load_rbm(n, seed) for n in ("canon", "w0", "canon_wp1")}
    base = {n: E.load_baseline(n, seed, trw) for n in ("pca_frame", "pca_win", "mlp_ae", "gru_ae")}
    M = masks(te.shape, rng); res = {}
    for case, obs in M.items():
        miss = ~obs; r = {}
        wm = te * obs
        rm = lambda est: float(np.sqrt(((est - te)[miss] ** 2).mean()))
        r["zero_fill"] = rm(wm)
        for n, m in rbm.items(): r[f"rbm_{n}"] = rm(rbm_impute(m, wm, obs))
        for n, b in base.items(): r[n] = rm(torch_fill(b, te, obs))
        if case != "block": r["gauss_cond"] = rm(gauss_cond(wm, obs, mu, C))
        r["interp"] = rm(interp(wm, obs))
        res[case] = r
    json.dump({"seed": seed, "rmse": res}, open(RES, "w"), indent=1); print(f"[impute s{seed}] {time.time() - t0:.0f}s", flush=True)
