"""EXPLORATION H3: do the paper's design choices (learned variance, warmup/protocol, hidden size) matter for downstream linear probes? Battery of 13 targets, seeds 1-5.
Variants (all already trained, round-1): canon (learned variance, StandardScaler), gfix (fixed-variance Gaussian RTGaussianRBM), bern (Bernoulli RTRBM on MinMax data), legacy (old lr 0.001 protocol),
cH32 / cH128 (hidden size). env SEEDS. Output explore/family_s{seed}.json"""
import os, json, time, glob
import numpy as np, torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import explore_common as E
from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM; from sit_fuse_rtrbm.temporal.rtrbm import RTRBM  # noqa (needed for unpickling)
os.makedirs("experiments/signfix_rerun/explore", exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1").split(",")]; VARS = ["canon", "gfix", "bern", "legacy", "cH32", "cH128"]
for seed in SEEDS:
    RES = f"experiments/signfix_rerun/explore/family_s{seed}.json"
    if os.path.exists(RES): print("ALREADY", seed); continue
    t0 = time.time(); W = E.windows(seed); rng = np.random.default_rng(7000 + seed); tr, te = W["tr"], W["te"]
    trf, _, _ = E.split(seed); raw = np.concatenate([np.load(f).astype(np.float32) for f in trf]); ss = StandardScaler().fit(raw); mm = MinMaxScaler().fit(raw)
    to_mm = lambda w: mm.transform((w * ss.scale_ + ss.mean_).reshape(-1, E.NV)).reshape(w.shape).astype(np.float32)
    mtr, dtr = E.target_battery(tr, W["tr_phase"]); mte, dte = E.target_battery(te, W["te_phase"]); Ttr = {**mtr, **dtr}; Tte = {**mte, **dte}
    eps = np.unique(W["tr_ep"]); te_n = te + rng.normal(0, 0.5, te.shape).astype(np.float32); res = {}
    for name in VARS:
        m = torch.load(f"experiments/signfix_rerun/seeds/{name}_s{seed}/m.pt", weights_only=False); m.eval(); conv = to_mm if name == "bern" else (lambda w: w)
        def f(w):
            x = conv(w)
            with torch.no_grad(): return torch.cat([m.forward(torch.as_tensor(x[s:s + 1024])).mean(1) for s in range(0, len(x), 1024)]).numpy()
        etr, ete, etn = f(tr), f(te), f(te_n); mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd; r = {}
        for k in Ttr:
            fm = Ridge(alpha=1.0).fit(Z(etr), Ttr[k]); r[k] = {"full": float(fm.score(Z(ete), Tte[k])), "noise": float(fm.score(Z(etn), Tte[k]))}
            v10 = []
            for rep in range(5):
                sel = rng.choice(eps, 10, replace=False); idx = np.isin(W["tr_ep"], sel); v10.append(Ridge(alpha=1.0).fit(Z(etr[idx]), Ttr[k][idx]).score(Z(ete), Tte[k]))
            r[k]["n10"] = float(np.mean(v10))
        res[name] = r
    json.dump({"seed": seed, "res": res}, open(RES, "w"), indent=1); print(f"[family s{seed}] {time.time() - t0:.0f}s", flush=True)
