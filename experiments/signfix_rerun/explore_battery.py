"""EXPLORATION H: battery of 13 kinematic/dynamic targets (8 magnitude-type, 5 direction-type), ridge probes on frozen embeddings. env SEEDS. Output explore/battery_s{seed}.json
Conditions: full labels (70 train episodes), 10 labelled episodes (mean of 5 draws), and test windows with added N(0,0.5^2) noise (probe trained clean)."""
import os, json, time
import numpy as np
from sklearn.linear_model import Ridge
import explore_common as E
os.makedirs("experiments/signfix_rerun/explore", exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1").split(",")]
NAMES = list(E.RBM_MODELS) + list(E.BASE_MODELS[:4]) + ["rawmean", "untrained_rbm", "rand_sig", "rawabs"]
for seed in SEEDS:
    RES = f"experiments/signfix_rerun/explore/battery_s{seed}.json"
    if os.path.exists(RES): print("ALREADY", seed); continue
    t0 = time.time(); W = E.windows(seed); rng = np.random.default_rng(4000 + seed); tr, te = W["tr"], W["te"]
    mtr, dtr = E.target_battery(tr, W["tr_phase"]); mte, dte = E.target_battery(te, W["te_phase"]); Ttr = {**mtr, **dtr}; Tte = {**mte, **dte}
    eps = np.unique(W["tr_ep"]); te_noisy = te + rng.normal(0, 0.5, te.shape).astype(np.float32); res = {}
    for name in NAMES:
        f = E.embedder(name, seed, tr); etr, ete, etn = f(tr), f(te), f(te_noisy); mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd; r = {}
        for k in Ttr:
            full = Ridge(alpha=1.0).fit(Z(etr), Ttr[k]); r[k] = {"full": float(full.score(Z(ete), Tte[k])), "noise": float(full.score(Z(etn), Tte[k]))}
            v10 = []
            for rep in range(5):
                sel = rng.choice(eps, 10, replace=False); idx = np.isin(W["tr_ep"], sel); v10.append(Ridge(alpha=1.0).fit(Z(etr[idx]), Ttr[k][idx]).score(Z(ete), Tte[k]))
            r[k]["n10"] = float(np.mean(v10))
        res[name] = r
    json.dump({"seed": seed, "targets": {"magnitude": list(mtr), "direction": list(dtr)}, "res": res}, open(RES, "w"), indent=1); print(f"[battery s{seed}] {time.time() - t0:.0f}s", flush=True)
