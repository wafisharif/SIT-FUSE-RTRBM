"""CONFIRMATORY Study C (notes/PREREGISTRATION_downstream_probes.md): magnitude/direction probe battery on seeds 6-15.
One seed per call: env SEED. Output confirm/battery_s{seed}.json. Same noise draw and same 10-episode draws for every encoder (paired design)."""
import os, json, time
import numpy as np, torch
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import explore_common as E
from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM; from sit_fuse_rtrbm.temporal.rtrbm import RTRBM  # noqa (unpickling)
os.makedirs("experiments/signfix_rerun/confirm", exist_ok=True)
SEED = int(os.environ["SEED"]); RES = f"experiments/signfix_rerun/confirm/battery_s{SEED}.json"
if os.path.exists(RES): print("ALREADY", SEED); raise SystemExit
NAMES = ["canon", "w0", "canon_wp1", "gfix", "bern", "pca_frame", "pca_win", "mlp_ae", "gru_ae", "rawmean", "rand_sig", "rawabs", "untrained_rbm"]
RF_NAMES = ["canon", "rawmean", "pca_win", "mlp_ae"]; RF_T = ["speed", "kinetic", "pos_range", "act_energy"]
t0 = time.time(); W = E.windows(SEED); rng = np.random.default_rng(9000 + SEED); tr, te = W["tr"], W["te"]
trf, _, _ = E.split(SEED); raw = np.concatenate([np.load(f).astype(np.float32) for f in trf]); ss = StandardScaler().fit(raw); mm = MinMaxScaler().fit(raw)
to_mm = lambda w: mm.transform((w * ss.scale_ + ss.mean_).reshape(-1, E.NV)).reshape(w.shape).astype(np.float32)
mtr, dtr = E.target_battery(tr, W["tr_phase"]); mte, dte = E.target_battery(te, W["te_phase"]); Ttr = {**mtr, **dtr}; Tte = {**mte, **dte}
eps = np.unique(W["tr_ep"]); te_n = te + rng.normal(0, 0.5, te.shape).astype(np.float32)
sels = [rng.choice(eps, 10, replace=False) for _ in range(5)]; idxs = [np.isin(W["tr_ep"], s) for s in sels]; sub = rng.choice(len(tr), 2500, replace=False)


def get_embedder(name):
    if name in ("gfix", "bern"):
        m = torch.load(f"experiments/signfix_rerun/seeds/{name}_s{SEED}/m.pt", weights_only=False); m.eval(); conv = to_mm if name == "bern" else (lambda w: w)
        def f(w):
            x = conv(w)
            with torch.no_grad(): return torch.cat([m.forward(torch.as_tensor(x[s:s + 1024])).mean(1) for s in range(0, len(x), 1024)]).numpy()
        return f
    return E.embedder(name, SEED, tr)


res = {}
for name in NAMES:
    f = get_embedder(name); etr, ete, etn = f(tr), f(te), f(te_n); mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd; r = {}
    for k in Ttr:
        fm = Ridge(alpha=1.0).fit(Z(etr), Ttr[k]); r[k] = {"F": float(fm.score(Z(ete), Tte[k])), "N": float(fm.score(Z(etn), Tte[k]))}
        r[k]["L"] = float(np.mean([Ridge(alpha=1.0).fit(Z(etr[ix]), Ttr[k][ix]).score(Z(ete), Tte[k]) for ix in idxs]))
    if name in RF_NAMES:
        for k in RF_T:
            for cond, ix in (("rfL", np.where(idxs[0])[0]), ("rfF", sub)):
                rf = RandomForestRegressor(30, min_samples_leaf=3, max_features=0.3, random_state=0, n_jobs=1).fit(Z(etr[ix]), Ttr[k][ix]); r[k][cond] = float(rf.score(Z(ete), Tte[k]))
    res[name] = r
json.dump({"seed": SEED, "targets": {"magnitude": list(mtr), "direction": list(dtr)}, "res": res}, open(RES, "w"), indent=1); print(f"[confirm s{SEED}] {time.time() - t0:.0f}s", flush=True)
