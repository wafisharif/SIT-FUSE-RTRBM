"""EXPLORATION A: dynamics-defined anomaly detection, RTRBM free energy / prediction error vs baselines. env: SEEDS (comma list). Output: explore/anomaly_s{seed}.json
Normal = unmodified held-out test windows (random half); anomalous = modified copies of the other half. Score -> AUROC. Models/hyperparameters are the round-1 ones, not retuned."""
import os, sys, json, time
import numpy as np
import explore_common as E
import round2_common as R2
os.makedirs("experiments/signfix_rerun/explore", exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1").split(",")]


def make_anoms(w, other, rng):
    """w: (n,T,NV) windows to modify; other: pool of windows from other episodes for splices. Returns dict type -> modified array."""
    n, Tt, nv = w.shape; A = {}
    A["reverse"] = w[:, ::-1].copy()
    A["shuffle"] = np.stack([x[rng.permutation(Tt)] for x in w])
    o = other[rng.integers(0, len(other), n)]; A["splice"] = np.concatenate([w[:, :Tt // 2], o[:, Tt // 2:]], 1)
    lv = w.copy()
    for i in range(n): ch = rng.choice(nv, nv // 5, replace=False); lv[i, Tt // 2:, ch] += 2.0
    A["levelshift"] = lv
    dr = w.copy()
    for i in range(n): ch = rng.choice(nv, nv // 5, replace=False); dr[i][:, ch] = 0.0
    A["dropout"] = dr
    nb = w.copy(); nb[:, -6:] += rng.normal(0, 1.0, nb[:, -6:].shape).astype(np.float32); A["noiseburst"] = nb
    return A


def scores_all(W, seed):
    trw = W["tr"]; S = {}
    sets = {}
    # baselines fit once
    base = {n: E.load_baseline(n, seed, trw) for n in E.BASE_MODELS}
    rbm = {n: E.load_rbm(n, seed) for n in ("canon", "w0", "canon_wp1")}
    Xtr, Ytr = R2.lagged(trw, 5); from sklearn.linear_model import Ridge; ar5 = Ridge(alpha=1.0).fit(Xtr, Ytr)
    fr = trw.reshape(-1, E.NV); mu = fr.mean(0); C = np.cov(fr.T) + 1e-3 * np.eye(E.NV); Ci = np.linalg.inv(C)
    df = (trw[:, 1:] - trw[:, :-1]).reshape(-1, E.NV); Cd = np.linalg.inv(np.cov(df.T) + 1e-3 * np.eye(E.NV)); mud = df.mean(0)

    def score(w):
        out = {}
        for n, m in rbm.items():
            s = E.rbm_steps(m, w); out[f"{n}:fe"] = s["fe"].mean(1); out[f"{n}:pe"] = s["pe"][:, R2.T0:].mean(1); out[f"{n}:re"] = s["re"].mean(1)
        for n, b in base.items():
            r = b.recon(w)
            if n == "gru_pred": out[f"{n}:err"] = ((w[:, 1:] - r[:, 1:]) ** 2).sum(2).mean(1)
            else: out[f"{n}:err"] = ((w - r) ** 2).sum(2).mean(1)
        p = np.zeros_like(w); Xte, _ = R2.lagged(w, 5); p[:, R2.T0:] = ar5.predict(Xte).reshape(len(w), E.T - R2.T0, E.NV); out["ar5:err"] = ((w - p)[:, R2.T0:] ** 2).sum(2).mean(1)
        d = w - mu; out["mahal_frame"] = np.einsum("ntk,kl,ntl->nt", d, Ci, d).mean(1)
        dd = (w[:, 1:] - w[:, :-1]) - mud; out["mahal_diff"] = np.einsum("ntk,kl,ntl->nt", dd, Cd, dd).mean(1)
        return out
    return score


for seed in SEEDS:
    RES = f"experiments/signfix_rerun/explore/anomaly_s{seed}.json"
    if os.path.exists(RES): print("ALREADY", seed); continue
    t0 = time.time(); W = E.windows(seed); score = scores_all(W, seed); rng = np.random.default_rng(1000 + seed)
    te = W["te"]; perm = rng.permutation(len(te)); half = len(te) // 2; norm_idx, an_idx = perm[:half], perm[half:2 * half]
    sn = score(te[norm_idx]); anoms = make_anoms(te[an_idx], te[norm_idx], rng); res = {}
    for typ, wa in anoms.items():
        sa = score(wa); res[typ] = {k: E.auroc(sn[k], sa[k]) for k in sn}
    json.dump({"seed": seed, "auroc": res}, open(RES, "w"), indent=1)
    print(f"[anomaly s{seed}] done {time.time() - t0:.0f}s", flush=True)
