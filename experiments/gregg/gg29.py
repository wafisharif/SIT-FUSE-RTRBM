"""PREREGISTRATION_29: fair non-recurrent controls. W0T = W'=0 with the pilot-selected recipe (lr 0.03, sigma from epoch 15,
150 epochs); DE = W'=0 on delay-embedded input [x_t, x_{t-5}, x_{t-10}] with X's recipe.
Levels: J12, J2, J1v (GG_INPUT=G12) and C2, C1v (GG_INPUT=SEG7).

usage:  GG_INPUT=G12 python3 gg29.py train SECONDS J12:W0T:FOLD ...
        GG_INPUT=G12 python3 gg29.py eval J12 FOLD ...          (-> gg/p29_<LEVEL>_f<fold>.json/.npz)
"""
import json
import os
import sys
import time

os.environ.setdefault("GG_SELECT", "harmonic")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
import gg_run as GR
import gg28
import cm_lf_est as E
import cm_run as R
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator

assert GR.SELECT == "harmonic" and GR.SCOREMASK == "own"
OUT = GR.OUT
LAGS = (0, 5, 10)
RECIPE = {"W0T": dict(lr=0.03, warm=15, total=150), "DE": dict(lr=0.3, warm=15, total=30)}
LEVELS_G12 = {"J12": ("cols", list(range(12)), "models"), "J2": ("cols", [5, 9], "models_27/J2"), "J1v": ("diff", 5, "models_28/J1v")}
LEVELS_SEG = {"C2": ("cols", [2, 4], "models_27/C2"), "C1v": ("diff", 2, "models_28/C1v")}
LEVELS = LEVELS_G12 if GR.INPUT == "G12" else LEVELS_SEG


def base(P, level):
    kind, arg, _ = LEVELS[level]
    P = np.asarray(P, np.float64)
    if kind == "cols":
        return np.ascontiguousarray(P[:, arg]).astype(np.float32)
    return gg28.augment(P, col=arg)


def delay(X, lags=LAGS):
    n = len(X)
    return np.concatenate([X[np.maximum(np.arange(n) - L, 0)] for L in lags], 1).astype(np.float32)


def transform(P, level, ctrl):
    b = base(P, level)
    return delay(b) if ctrl == "DE" else b


def train_windows(level, ctrl, fold):
    trs, _ = GR.fold_subjects(fold)
    pos = gg28.window_positions(trs, fold)
    cache = {s: [transform(t["P"], level, ctrl) for t in GR.subj(s)] for s in trs}
    return np.stack([cache[s][i][k * GR.T:(k + 1) * GR.T] for s, i, k in pos]).astype(np.float32), pos


def scaler(level, ctrl, fold):
    from sklearn.preprocessing import StandardScaler
    W, _ = train_windows(level, ctrl, fold)
    return StandardScaler().fit(W.reshape(-1, W.shape[2])), W


def model_dir(level, ctrl, fold):
    if ctrl in ("canon_wp1", "w0"):
        return f"{OUT}/{LEVELS[level][2]}/{ctrl}_f{fold}"
    return f"{OUT}/models_29/{level}/{ctrl}_f{fold}"


def train(level, ctrl, fold, deadline):
    rc = RECIPE[ctrl]
    out = model_dir(level, ctrl, fold)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"):
        return "done"
    sc, W = scaler(level, ctrl, fold)
    Z = ((W - sc.mean_) / sc.scale_).astype(np.float32)
    rs = np.random.RandomState(fold)
    va = Z[np.sort(rs.choice(len(Z), max(1, len(Z) // 10), replace=False))]
    trd, vad = R.dset(Z[np.random.RandomState(fold).permutation(len(Z))]), R.dset(va)
    P, H = f"{out}/m.pt", f"{out}/h.json"
    if os.path.exists(H):
        h = json.load(open(H)); m = torch.load(P, weights_only=False)
    else:
        torch.manual_seed(fold)
        m = R.V(n_visible=Z.shape[2], n_hidden=R.NH, learning_rate=rc["lr"])
        with torch.no_grad():
            m.W_prime.zero_()
        h = {"epoch": 0, "train": [], "val": [], "sig": [], "n_windows": int(len(Z)), "level": level, "ctrl": ctrl, "recipe": rc,
             "zero_baseline": float((Z.astype(np.float64) ** 2).sum((1, 2)).mean())}
    for ep in range(h["epoch"], rc["total"]):
        if time.time() > deadline:
            return "partial"
        torch.manual_seed(fold * 1000 + ep)
        m.sigma.requires_grad_(ep >= rc["warm"])
        m.W_prime.requires_grad_(False)
        try:
            m.fit(trd, batch_size=R.BS, epochs=1)
        except RuntimeError as ex:
            json.dump({"level": level, "ctrl": ctrl, "fold": fold, "diverged": True, "epoch": ep, "error": str(ex)[:120]},
                      open(f"{out}/done.json", "w"))
            return "diverged"
        with torch.no_grad():
            vm, _ = m.reconstruct(vad)
        h["epoch"] = ep + 1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.detach().mean()))
        torch.save(m, P + ".tmp"); os.replace(P + ".tmp", P)
        json.dump(h, open(H + ".tmp", "w")); os.replace(H + ".tmp", H)
    json.dump({"level": level, "ctrl": ctrl, "fold": fold, "n_windows": h["n_windows"], "train_mse_final": h["train"][-1],
               "zero_baseline": h["zero_baseline"], "explained": 1 - h["train"][-1] / h["zero_baseline"],
               "sigma_mean": h["sig"][-1], "wprime_absmax": float(m.W_prime.detach().abs().max())},
              open(f"{out}/done.json", "w"), indent=1)
    return "done"


def evaluate(level, fold):
    tag = f"p29_{level}_f{fold}"
    f_out = f"{OUT}/{tag}.json"
    if os.path.exists(f_out):
        return
    t0 = time.time()
    trs, tes = GR.fold_subjects(fold)
    raw = {s: GR.subj(s) for s in trs + tes}
    sc_b, _ = scaler(level, "W0T", fold)          # base-input scaler (X, X-w0, W0T and LIN all use the base input)
    sc_d, _ = scaler(level, "DE", fold)
    nc = sc_b.mean_.shape[0]
    est_spec = [("X", "canon_wp1", "base"), ("X-w0", "w0", "base"), ("W0T", "W0T", "base"), ("DE", "DE", "delay"), ("LIN", None, "base")]
    res = {"fold": fold, "level": level, "train": trs, "test": tes, "est": {}, "pair_scores": {}}
    frames = {}
    for lab, ctrl, inp in est_spec:
        sc = sc_d if inp == "delay" else sc_b
        TR = {s: [dict(t, P=transform(t["P"], level, "DE" if inp == "delay" else "W0T")) for t in raw[s]] for s in trs + tes}
        kind = "LIN" if ctrl is None else "RT"
        m = None if ctrl is None else torch.load(f"{model_dir(level, ctrl, fold)}/m.pt", weights_only=False).eval()
        F = {s: GR.feats(kind, TR[s], sc, m) for s in trs + tes}
        Xs = np.concatenate([F[s][i][G.scored(t, "R", G.DECISION)] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        Xp = np.concatenate([F[s][i][G.scored(t, "R", G.DECISION) - 1] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        nF = Xs.shape[1] // 2
        if kind == "LIN":
            Zarg = Xs[:, :nF]
        else:   # the current-frame block of the model's standardised input (all of it for X, X-w0, W0T)
            Zarg = np.concatenate([((t["P"] - sc.mean_) / sc.scale_)[G.scored(t, "R", G.DECISION)][:, :nc] for s in trs for t in TR[s]]).astype(np.float64)
        est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0), select="harmonic")
        est.fit(Xs, Xp, scale=np.r_[np.ones(nF), Xs[:, nF:].std(0)] if kind == "LIN" else None, Z=Zarg)
        res["pair_scores"][lab] = est.projector.pair_scores_
        ph = {s: [est.track(*est.raw_phase(x.astype(np.float64))) for x in F[s]] for s in trs + tes}
        P_ = np.concatenate([p[G.scored(t, "R", G.DECISION)] for s in trs for p, t in zip(ph[s], TR[s])])
        Y_ = np.concatenate([t["phR"][G.scored(t, "R", G.DECISION)] for s in trs for t in TR[s]])
        sg, dl = E.calibrate(P_, Y_)
        res["est"][lab] = {"_cal": [int(sg), float(dl)]}
        for s in tes:
            idx = [G.scored(t, "R", None) for t in TR[s]]
            p = np.concatenate([q[i] for q, i in zip(ph[s], idx)]); y = np.concatenate([t["phR"][i] for t, i in zip(TR[s], idx)])
            g = np.concatenate([t["grp"][i] for t, i in zip(TR[s], idx)])
            e = E.circ_err_pct(E.apply_cal(p, sg, dl), y)
            res["est"][lab][s] = {"R": G.summarize(e, g)}
            frames[f"{lab}|{s}|err"] = e.astype(np.float32)
            if lab == "X":
                frames[f"{s}|grp"] = g
                frames[f"{s}|trial"] = np.concatenate([np.full(len(i), k, np.int32) for k, i in enumerate(idx)])
                frames[f"{s}|frame"] = np.concatenate(idx).astype(np.int32)
        del F, TR
    np.savez_compressed(f"{OUT}/{tag}.npz", **frames)
    json.dump(res, open(f_out + ".tmp", "w"), indent=1); os.replace(f_out + ".tmp", f_out)
    print(tag, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    os.environ["TQDM_DISABLE"] = "1"
    torch.set_num_threads(int(os.environ.get("GG27_THREADS", "2")))
    if sys.argv[1] == "train":
        dl = time.time() + float(sys.argv[2])
        for job in sys.argv[3:]:
            lv, ct, fo = job.split(":")
            assert lv in LEVELS, (lv, GR.INPUT)
            st = train(lv, ct, int(fo), dl); print(job, st, flush=True)
            if st == "partial":
                break
    elif sys.argv[1] == "eval":
        lv = sys.argv[2]; assert lv in LEVELS
        for a in sys.argv[3:]:
            evaluate(lv, int(a))
