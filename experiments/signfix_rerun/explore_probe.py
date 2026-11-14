"""EXPLORATION F+G: label-efficient probes and test-time noise robustness of the frozen embeddings. env SEEDS. Output explore/probe_s{seed}.json
F: ridge probe trained on windows from n labelled TRAIN episodes (n in 2,5,10,25,all), R2 on clean held-out test windows (targets: phase, speed, reach_trend).
G: probe trained on clean train embeddings, evaluated on test windows with additive N(0, s^2) noise (s in 0.25, 0.5, 1.0 standardised units)."""
import os, json, time
import numpy as np, torch
from sklearn.linear_model import Ridge
import explore_common as E
os.makedirs("experiments/signfix_rerun/explore", exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1").split(",")]


def targets(w, ph):
    return {"phase": ph, "speed": np.abs(w[:, :, 20:40]).mean((1, 2)), "reach_trend": w[:, -5:, 43:46].mean((1, 2)) - w[:, :5, 43:46].mean((1, 2))}


def embed_fn(name, seed, trw):
    if name in E.RBM_MODELS:
        m = E.load_rbm(name, seed)
        def f(w):
            out = []
            with torch.no_grad():
                for s in range(0, len(w), 1024): out.append(m.forward(torch.as_tensor(w[s:s + 1024])).mean(1))
            return torch.cat(out).numpy()
        return f
    return E.load_baseline(name, seed, trw).embed


for seed in SEEDS:
    RES = f"experiments/signfix_rerun/explore/probe_s{seed}.json"
    if os.path.exists(RES): print("ALREADY", seed); continue
    t0 = time.time(); W = E.windows(seed); rng = np.random.default_rng(3000 + seed)
    tr, te = W["tr"], W["te"]; ttr, tte = targets(tr, W["tr_phase"]), targets(te, W["te_phase"]); eps = np.unique(W["tr_ep"])
    names = list(E.RBM_MODELS) + ["pca_frame", "pca_win", "mlp_ae", "gru_ae"]
    res = {"F": {}, "G": {}}
    raw_tr, raw_te = tr.mean(1), te.mean(1); rawf = lambda w: w.mean(1)
    for name in names + ["rawmean"]:
        f = rawf if name == "rawmean" else embed_fn(name, seed, tr)
        etr, ete = f(tr), f(te); mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd
        for n_ep in (2, 5, 10, 25, len(eps)):
            vals = {k: [] for k in ttr}
            for rep in range(5 if n_ep < len(eps) else 1):
                sel = rng.choice(eps, n_ep, replace=False) if n_ep < len(eps) else eps; idx = np.isin(W["tr_ep"], sel)
                for k in ttr: vals[k].append(Ridge(alpha=1.0).fit(Z(etr[idx]), ttr[k][idx]).score(Z(ete), tte[k]))
            for k in ttr: res["F"].setdefault(name, {}).setdefault(str(n_ep), {})[k] = float(np.mean(vals[k]))
        probes = {k: Ridge(alpha=1.0).fit(Z(etr), ttr[k]) for k in ttr}
        for s in (0.0, 0.25, 0.5, 1.0):
            nz = te + rng.normal(0, s, te.shape).astype(np.float32) if s > 0 else te; en = f(nz)
            for k in ttr: res["G"].setdefault(name, {}).setdefault(str(s), {})[k] = float(probes[k].score(Z(en), tte[k]))
    json.dump({"seed": seed, **res}, open(RES, "w"), indent=1); print(f"[probe s{seed}] {time.time() - t0:.0f}s", flush=True)
