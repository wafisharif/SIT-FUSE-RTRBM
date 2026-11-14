"""EXPLORATION B v2 (replaces explore_generate.py, whose discriminator was invalid: it used within-sample CV on overlapping stride-1 windows, so even real train-vs-test windows got AUC 0.99 (episode leakage), and generated length 20 != real length 30).
v2: generators produce length-T=30 windows. Discriminator (RandomForest on window features) is trained on [real TRAIN windows (class 0) vs generated set A (class 1)] and evaluated on
[real TEST windows (class 0) vs fresh generated set B (class 1)] -> AUC (0.5 = indistinguishable). 'real_bootstrap' = disjoint real TRAIN windows used as the generator = the achievable floor (train->test episode shift).
Also MMD^2 (generated B vs real test; standardised features) and TSTR R^2. env SEEDS. Output explore/generate2_s{seed}.json"""
import os, json, time
import numpy as np, torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Ridge
import explore_common as E, round2_common as R2
os.makedirs("experiments/signfix_rerun/explore", exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1").split(",")]; NA, NB, L = 1000, 600, E.T


def feats(w): return np.concatenate([w.mean(1), w.std(1), np.abs(np.diff(w, axis=1)).mean(1)], 1)


def mmd2(a, b):
    a = a[:400]; b = b[:400]; d = np.concatenate([a, b]); sd = np.median(np.linalg.norm(d[:200, None] - d[None, :200], axis=2)) + 1e-8
    k = lambda x, y: np.exp(-((x[:, None] - y[None]) ** 2).sum(2) / (2 * sd ** 2)); return float(k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean())


def tstr(gen, te):
    tg, tt = E.target_battery(gen, np.zeros(len(gen)))[0], E.target_battery(te, np.zeros(len(te)))[0]
    return {k: float(Ridge(alpha=1.0).fit(gen.mean(1), tg[k]).score(te.mean(1), tt[k])) for k in ("speed", "kinetic", "pos_range", "act_energy")}


for seed in SEEDS:
    RES = f"experiments/signfix_rerun/explore/generate2_s{seed}.json"
    if os.path.exists(RES): print("ALREADY", seed); continue
    t0 = time.time(); W = E.windows(seed); rng = np.random.default_rng(5000 + seed); torch.manual_seed(seed)
    tr = W["tr"]; te = W["te"][rng.permutation(len(W["te"]))[:NB]]; perm = rng.permutation(len(tr)); real_tr = tr[perm[:NA]]
    fr = tr.reshape(-1, E.NV); mu = fr.mean(0); C = np.cov(fr.T) + 1e-4 * np.eye(E.NV)
    Xtr, Ytr = R2.lagged(tr, 5); ar = Ridge(alpha=1.0).fit(Xtr, Ytr); Cr = np.cov((Ytr - ar.predict(Xtr)).T) + 1e-4 * np.eye(E.NV)

    def gen_ar(n):
        g = rng.multivariate_normal(mu, C, (n, 5)).astype(np.float32); seq = list(np.transpose(g, (1, 0, 2)))
        for t in range(5, L):
            hist = np.concatenate([seq[t - 1 - j] for j in range(5)], 1); seq.append((ar.predict(hist) + rng.multivariate_normal(np.zeros(E.NV), Cr, n)).astype(np.float32))
        return np.stack(seq, 1)
    rbms = {n: E.load_rbm(n, seed) for n in ("canon", "w0", "canon_wp1")}
    G = {f"rbm_{n}": (lambda k, m=m: m.sample(k, L, 100).numpy()) for n, m in rbms.items()}
    G["iid_gauss"] = lambda k: rng.multivariate_normal(mu, C, (k, L)).astype(np.float32); G["ar5_gauss"] = gen_ar
    pools = {"real_bootstrap": perm[NA:]}; cnt = {"n": 0}
    G["real_bootstrap"] = lambda k: tr[rng.choice(pools["real_bootstrap"], k, replace=False)]
    Ft = feats(te); Fr = feats(real_tr); res = {}
    for name, g in G.items():
        gA, gB = g(NA), g(NB); FA, FB = feats(gA), feats(gB)
        clf = RandomForestClassifier(200, random_state=0, n_jobs=1).fit(np.concatenate([Fr, FA]), np.r_[np.zeros(len(Fr)), np.ones(len(FA))])
        p = clf.predict_proba(np.concatenate([Ft, FB]))[:, 1]; y = np.r_[np.zeros(len(Ft)), np.ones(len(FB))]; sd_ = Ft.std(0) + 1e-8
        res[name] = {"disc_auc": float(roc_auc_score(y, p)), "mmd2": mmd2((Ft - Ft.mean(0)) / sd_, (FB - Ft.mean(0)) / sd_), "tstr": tstr(gB, te), "finite": bool(np.isfinite(gB).all())}
    json.dump({"seed": seed, "res": res}, open(RES, "w"), indent=1); print(f"[generate2 s{seed}] {time.time() - t0:.0f}s", flush=True)
