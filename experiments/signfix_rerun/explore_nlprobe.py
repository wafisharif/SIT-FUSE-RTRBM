"""EXPLORATION H2: does the RBM magnitude-target advantage survive a NONLINEAR probe? (RandomForest / small MLP on frozen embeddings) env SEEDS. Output explore/nlprobe_s{seed}.json"""
import os, json, time
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import explore_common as E
os.makedirs("experiments/signfix_rerun/explore", exist_ok=True)
SEEDS = [int(os.environ["SEED"])]; ONE = os.environ["ENC"]; os.makedirs("experiments/signfix_rerun/explore/nl", exist_ok=True)
NAMES = ["canon", "w0", "canon_wp1", "pca_frame", "pca_win", "mlp_ae", "gru_ae", "rawmean", "rand_sig"]; TG = ["speed", "kinetic", "pos_range", "act_energy", "reach_trend"]
for seed in SEEDS:
    RES = f"experiments/signfix_rerun/explore/nl/{ONE}_s{seed}.json"
    if os.path.exists(RES): print("ALREADY", seed); continue
    t0 = time.time(); W = E.windows(seed); rng = np.random.default_rng(6000 + seed); tr, te = W["tr"], W["te"]
    a, b = E.target_battery(tr, W["tr_phase"]); Ttr = {**a, **b}; a, b = E.target_battery(te, W["te_phase"]); Tte = {**a, **b}; eps = np.unique(W["tr_ep"]); res = {}
    sel = rng.choice(eps, 10, replace=False); idx10 = np.isin(W["tr_ep"], sel); sub = rng.choice(len(tr), 2500, replace=False)
    for name in [ONE]:
        f = E.embedder(name, seed, tr); etr, ete = f(tr), f(te); mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd; r = {}
        for k in TG:
            r[k] = {}
            for cond, idx in (("n10", np.where(idx10)[0]), ("full3000", sub)):
                rf = RandomForestRegressor(30, min_samples_leaf=3, max_features=0.3, random_state=0, n_jobs=1).fit(Z(etr[idx]), Ttr[k][idx]); r[k][f"rf_{cond}"] = float(rf.score(Z(ete), Tte[k]))
                ml = MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=120, early_stopping=False, random_state=0).fit(Z(etr[idx]), (Ttr[k][idx] - Ttr[k][idx].mean()) / (Ttr[k][idx].std() + 1e-8))
                p = ml.predict(Z(ete)) * (Ttr[k][idx].std() + 1e-8) + Ttr[k][idx].mean(); r[k][f"mlp_{cond}"] = float(1 - ((Tte[k] - p) ** 2).sum() / ((Tte[k] - Tte[k].mean()) ** 2).sum())
        res[name] = r
    json.dump({"seed": seed, "enc": ONE, "res": res}, open(RES, "w"), indent=1); print(f"[nlprobe s{seed}] {time.time() - t0:.0f}s", flush=True)
