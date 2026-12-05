"""Batch 29 development pilot (Camargo development subjects AB06-AB14 only, no labels).
Question: under which training recipe does the non-recurrent RBM (W' = 0) actually learn on thin inputs?
Criterion: fraction of held-out windows reconstructed, 1 - val MSE / zero-prediction baseline.
Train windows from AB06-AB11, validation windows from AB12-AB14 (subject-level split).
Channel sets: P14 (all 14 joint angles), P2 (right hip flexion + right knee), P1v (right hip flexion + its difference).
usage: python3 cm29_pilot.py SET:MODEL:CONFIG ...   -> p29/pilot_<SET>_<MODEL>_<CONFIG>.json"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, f"{os.path.dirname(os.path.dirname(HERE))}/src")
import cm_lf_data as D
import cm_run as R

OUT = f"{HERE}/p29"
T, CAP = 30, 400
TRAIN_S, VAL_S = D.DEV[:6], D.DEV[6:]
HIP, KNEE = 2, 5
# recipe: (learning rate, epoch at which sigma starts learning, total epochs)
CONFIGS = {"base": (0.3, 15, 30), "lr0.1": (0.1, 15, 30), "lr0.03": (0.03, 15, 30), "lr1": (1.0, 15, 30),
           "sigfix": (0.3, 999, 30), "sig0": (0.3, 0, 30), "ep90": (0.3, 15, 90),
           # round 2 (after round 1): combinations of the two helpful changes
           "lr0.03ep90": (0.03, 15, 90), "lr0.1ep90": (0.1, 15, 90), "lr0.03ep150": (0.03, 15, 150)}
LAGS = (0, 5, 10)        # round 2: delay-embedded input (current frame and copies 5 and 10 frames back)


def delay(X, lags=LAGS):
    """stack x_t, x_{t-5}, x_{t-10} (the first frames repeat frame 0)."""
    n = len(X)
    return np.concatenate([X[np.maximum(np.arange(n) - L, 0)] for L in lags], 1)


def chan(P, cs):
    P = np.asarray(P, np.float64)
    if cs.endswith("de"):
        return delay(chan(P, cs[:-2]))
    if cs == "P14":
        return P
    if cs == "P2":
        return P[:, [HIP, KNEE]]
    if cs == "P1v":
        return np.stack([P[:, HIP], np.r_[0.0, np.diff(P[:, HIP])]], 1)
    raise ValueError(cs)


def windows(subjects, seed=0):
    """non-overlapping 30-frame windows of the 14 angles with the gg_run filters, capped at 400 per subject."""
    rng = np.random.RandomState(seed); out = []
    for s in subjects:
        ws = []
        for tr in D.subject(s):
            P = tr["P"]
            assert np.allclose(P[:, HIP], tr["theta"], atol=1e-4)
            for k in range(len(P) // T):
                w = P[k * T:(k + 1) * T]
                if w.std(0).mean() < 1.0 or np.abs(w).max() > 120 or np.abs(np.diff(w, axis=0)).max() > 40:
                    continue
                ws.append((s, tr["trial"], k))
        if len(ws) > CAP:
            ws = [ws[i] for i in np.sort(rng.choice(len(ws), CAP, replace=False))]
        out += ws
    return out


_TR = {}


def build(pos, cs):
    W = []
    for s, name, k in pos:
        if s not in _TR:
            _TR[s] = {t["trial"]: t["P"] for t in D.subject(s)}
        W.append(chan(_TR[s][name], cs)[k * T:(k + 1) * T])
    return np.stack(W).astype(np.float32)


def run(cs, model, cfg):
    f_out = f"{OUT}/pilot_{cs}_{model}_{cfg}.json"
    if os.path.exists(f_out):
        return
    from sklearn.preprocessing import StandardScaler
    t0 = time.time()
    lr, warm, total = CONFIGS[cfg]
    Wtr, Wva = build(windows(TRAIN_S), cs), build(windows(VAL_S), cs)
    sc = StandardScaler().fit(Wtr.reshape(-1, Wtr.shape[2]))
    Ztr = ((Wtr - sc.mean_) / sc.scale_).astype(np.float32); Zva = ((Wva - sc.mean_) / sc.scale_).astype(np.float32)
    base_va = float((Zva.astype(np.float64) ** 2).sum((1, 2)).mean())
    trd, vad = R.dset(Ztr[np.random.RandomState(0).permutation(len(Ztr))]), R.dset(Zva)
    torch.manual_seed(0)
    m = R.V(n_visible=Ztr.shape[2], n_hidden=R.NH, learning_rate=lr)
    if model == "w0":
        with torch.no_grad():
            m.W_prime.zero_()
    hist = []
    for ep in range(total):
        torch.manual_seed(ep)
        m.sigma.requires_grad_(ep >= warm)
        if model == "w0":
            m.W_prime.requires_grad_(False)
        try:
            m.fit(trd, batch_size=R.BS, epochs=1)
        except RuntimeError as ex:
            hist.append(dict(epoch=ep + 1, diverged=str(ex)[:80])); break
        if (ep + 1) % 5 == 0 or ep + 1 == total:
            with torch.no_grad():
                vm, _ = m.reconstruct(vad)
            hist.append(dict(epoch=ep + 1, train_mse=float(m.history["mse"][-1]), val_mse=float(vm), val_explained=1 - float(vm) / base_va))
    res = dict(set=cs, model=model, config=cfg, recipe=dict(lr=lr, sigma_from=warm, epochs=total), n_train=int(len(Ztr)), n_val=int(len(Zva)),
               val_zero_baseline=base_va, hist=hist, final_val_explained=hist[-1].get("val_explained"),
               wprime_absmax=float(m.W_prime.detach().abs().max()), seconds=round(time.time() - t0))
    json.dump(res, open(f_out, "w"), indent=1)
    print(cs, model, cfg, "val explained", res["final_val_explained"], res["seconds"], "s", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    os.environ["TQDM_DISABLE"] = "1"
    torch.set_num_threads(int(os.environ.get("GG27_THREADS", "1")))
    for job in sys.argv[1:]:
        run(*job.split(":"))
