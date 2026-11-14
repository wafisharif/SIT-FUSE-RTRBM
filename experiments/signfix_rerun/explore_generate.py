"""EXPLORATION B: sequence generation. RTRBM sample() vs simple generative baselines. env SEEDS. Output explore/generate_s{seed}.json
Generators: RBM variants (sample(n,20,gibbs 100)), AR(5)-Gaussian (ridge one-step + train residual noise, seeded from a real 5-frame prefix NOT used: seeded from N(mean,cov) frames),
iid-Gaussian frames (mean,cov), real-window bootstrap (reference ceiling: independent real windows from the TRAIN set).
Metrics vs held-out real TEST windows: discriminative AUC of a random-forest on window features (0.5 = indistinguishable, lower better, reported as AUC-0.5 distance), feature-RBF MMD^2,
TSTR R2 (ridge on mean-pooled windows trained on generated windows, predicting speed/phase-free targets on real test)."""
import os, json, time
import numpy as np, torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Ridge
import explore_common as E, round2_common as R2
os.makedirs("experiments/signfix_rerun/explore", exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1").split(",")]; NG = 600


def feats(w): return np.concatenate([w.mean(1), w.std(1), np.abs(np.diff(w, axis=1)).mean(1)], 1)


def mmd2(a, b, rng):
    a = a[:400]; b = b[:400]; d = np.concatenate([a, b]); sd = np.median(np.linalg.norm(d[:200, None] - d[None, :200], axis=2)) + 1e-8
    k = lambda x, y: np.exp(-((x[:, None] - y[None]) ** 2).sum(2) / (2 * sd ** 2))
    return float(k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean())


def tstr(gen, te, ttr_fn):
    out = {}
    tg, tt = ttr_fn(gen), ttr_fn(te)
    for k in ("speed", "kinetic", "pos_range", "act_energy"):
        out[k] = float(Ridge(alpha=1.0).fit(gen.mean(1), tg[k]).score(te.mean(1), tt[k]))
    return out


for seed in SEEDS:
    RES = f"experiments/signfix_rerun/explore/generate_s{seed}.json"
    if os.path.exists(RES): print("ALREADY", seed); continue
    t0 = time.time(); W = E.windows(seed); rng = np.random.default_rng(5000 + seed); torch.manual_seed(seed)
    tr, te = W["tr"], W["te"][rng.permutation(len(W["te"]))[:NG]]
    gens = {}
    for n in ("canon", "w0", "canon_wp1"):
        m = E.load_rbm(n, seed); gens[f"rbm_{n}"] = m.sample(NG, 20, 100).numpy()
    fr = tr.reshape(-1, E.NV); mu = fr.mean(0); C = np.cov(fr.T) + 1e-4 * np.eye(E.NV)
    gens["iid_gauss"] = rng.multivariate_normal(mu, C, (NG, 20)).astype(np.float32)
    Xtr, Ytr = R2.lagged(tr, 5); ar = Ridge(alpha=1.0).fit(Xtr, Ytr); resid = (Ytr - ar.predict(Xtr)); Cr = np.cov(resid.T) + 1e-4 * np.eye(E.NV)
    g = rng.multivariate_normal(mu, C, (NG, 5)).astype(np.float32); seq = list(np.transpose(g, (1, 0, 2)))
    for t in range(5, 20):
        hist = np.concatenate([seq[t - 1 - j] for j in range(5)], 1); seq.append((ar.predict(hist) + rng.multivariate_normal(np.zeros(E.NV), Cr, NG)).astype(np.float32))
    gens["ar5_gauss"] = np.stack(seq, 1)
    gens["real_bootstrap"] = tr[rng.choice(len(tr), NG, replace=False)]
    res = {}; Ft = feats(te)
    for name, gw in gens.items():
        Fg = feats(gw); X = np.concatenate([Ft, Fg]); y = np.r_[np.zeros(len(Ft)), np.ones(len(Fg))]
        p = cross_val_predict(RandomForestClassifier(100, random_state=0, n_jobs=1), X, y, cv=5, method="predict_proba")[:, 1]
        sd_ = Ft.std(0) + 1e-8; res[name] = {"disc_auc": float(roc_auc_score(y, p)), "mmd2": mmd2((Ft - Ft.mean(0)) / sd_, (Fg - Ft.mean(0)) / sd_, rng),
                                              "tstr": tstr(gw, te, lambda w: E.target_battery(w, np.zeros(len(w)))[0])}
    json.dump({"seed": seed, "res": res}, open(RES, "w"), indent=1); print(f"[generate s{seed}] {time.time() - t0:.0f}s", flush=True)
