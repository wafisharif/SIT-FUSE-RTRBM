"""PREREGISTRATION_30: how much history does the encoder need?
Part H: DE-L = W'=0 RBM on [x_t, x_{t-round(L/2)}, x_{t-L}], L in 0,3,6,10,20,30,60 frames (DE-10 = batch 29 DE model).
Part R: the existing RTRBM X with its recurrence cut to the last k frames, k in 1,4,7,11,21,31,61,inf (no training).
Levels: J12 (GG_INPUT=G12) and C2 (GG_INPUT=SEG7).

usage:  GG_INPUT=G12 python3 gg30.py train SECONDS J12:L:FOLD ...
        GG_INPUT=G12 python3 gg30.py eval J12 FOLD ...          (-> gg/p30_<LEVEL>_f<fold>.json/.npz)
"""
import json
import os
import sys
import time

os.environ.setdefault("GG_SELECT", "harmonic")
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
import gg_run as GR
import gg28
import gg29
import cm_lf_est as E
import cm_run as R
import learnergy.utils.constants as c
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator

OUT = GR.OUT
SPANS = [0, 3, 6, 10, 20, 30, 60]
LAGS = {L: (0, int(round(L / 2)), L) for L in SPANS}           # 3 -> (0, 2, 3); 10 -> (0, 5, 10) as batch 29
KS = [1, 4, 7, 11, 21, 31, 61, None]                          # None = unlimited (model.forward)
LEVELS = {"J12", "C2"} & set(gg29.LEVELS)
RECIPE = gg29.RECIPE["DE"]


def transform(P, level, L):
    return gg29.delay(gg29.base(P, level), lags=LAGS[L])


def train_windows(level, L, fold):
    trs, _ = GR.fold_subjects(fold)
    pos = gg28.window_positions(trs, fold)
    cache = {s: [transform(t["P"], level, L) for t in GR.subj(s)] for s in trs}
    return np.stack([cache[s][i][k * GR.T:(k + 1) * GR.T] for s, i, k in pos]).astype(np.float32), pos


def scaler(level, L, fold):
    from sklearn.preprocessing import StandardScaler
    W, _ = train_windows(level, L, fold)
    return StandardScaler().fit(W.reshape(-1, W.shape[2])), W


def model_dir(level, L, fold):
    if L == 10:
        return gg29.model_dir(level, "DE", fold)                # batch 29 DE, identical lags / recipe / windows
    return f"{OUT}/models_30/{level}/DE_L{L}_f{fold}"


def train(level, L, fold, deadline):
    assert L != 10
    out = model_dir(level, L, fold)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"):
        return "done"
    sc, W = scaler(level, L, fold)
    Z = ((W - sc.mean_) / sc.scale_).astype(np.float32)
    rs = np.random.RandomState(fold)
    va = Z[np.sort(rs.choice(len(Z), max(1, len(Z) // 10), replace=False))]
    trd, vad = R.dset(Z[np.random.RandomState(fold).permutation(len(Z))]), R.dset(va)
    P, H = f"{out}/m.pt", f"{out}/h.json"
    if os.path.exists(H):
        h = json.load(open(H)); m = torch.load(P, weights_only=False)
    else:
        torch.manual_seed(fold)
        m = R.V(n_visible=Z.shape[2], n_hidden=R.NH, learning_rate=RECIPE["lr"])
        with torch.no_grad():
            m.W_prime.zero_()
        h = {"epoch": 0, "train": [], "val": [], "sig": [], "n_windows": int(len(Z)), "level": level, "L": L, "lags": LAGS[L],
             "recipe": RECIPE, "zero_baseline": float((Z.astype(np.float64) ** 2).sum((1, 2)).mean())}
    for ep in range(h["epoch"], RECIPE["total"]):
        if time.time() > deadline:
            return "partial"
        torch.manual_seed(fold * 1000 + ep)
        m.sigma.requires_grad_(ep >= RECIPE["warm"])
        m.W_prime.requires_grad_(False)
        try:
            m.fit(trd, batch_size=R.BS, epochs=1)
        except RuntimeError as ex:
            json.dump({"level": level, "L": L, "fold": fold, "diverged": True, "epoch": ep, "error": str(ex)[:120]}, open(f"{out}/done.json", "w"))
            return "diverged"
        with torch.no_grad():
            vm, _ = m.reconstruct(vad)
        h["epoch"] = ep + 1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.detach().mean()))
        torch.save(m, P + ".tmp"); os.replace(P + ".tmp", P)
        json.dump(h, open(H + ".tmp", "w")); os.replace(H + ".tmp", H)
    json.dump({"level": level, "L": L, "fold": fold, "n_windows": h["n_windows"], "train_mse_final": h["train"][-1],
               "zero_baseline": h["zero_baseline"], "explained": 1 - h["train"][-1] / h["zero_baseline"],
               "wprime_absmax": float(m.W_prime.detach().abs().max())}, open(f"{out}/done.json", "w"), indent=1)
    return "done"


# ------------------------------------------------------------------------------------------------- Part R
def _probs(m, v, h):
    """hidden probabilities exactly as RTVarianceGaussianRBM.hidden_sampling (without the Bernoulli draw)."""
    sigma_sq = torch.pow(m.sigma, 2) + c.EPSILON
    act = F.linear(torch.div(v, sigma_sq), m.W.t()) + F.linear(h, m.W_prime, m.b)
    return torch.clamp(torch.sigmoid(act), 1e-6, 1 - 1e-6)


def truncated(m, Z, k):
    """(n, n_hidden) hidden probabilities with the recurrence restarted from h0 at frame max(0, t-k+1) for every t."""
    Z = torch.as_tensor(np.ascontiguousarray(Z, np.float32))
    n = len(Z)
    with torch.no_grad():
        if k is None:
            return m.forward(Z[None])[0].numpy()
        H = m.h0.unsqueeze(0).expand(n, -1).clone()
        t = torch.arange(n)
        for i in range(k):
            idx = t - (k - 1) + i
            valid = (idx >= 0).unsqueeze(1)
            Hn = _probs(m, Z[idx.clamp(min=0)], H)
            H = torch.where(valid, Hn, H)
        return H.numpy()


# ------------------------------------------------------------------------------------------------- evaluation
def evaluate(level, fold):
    tag = f"p30_{level}_f{fold}"
    f_out = f"{OUT}/{tag}.json"
    if os.path.exists(f_out):
        return
    t0 = time.time()
    trs, tes = GR.fold_subjects(fold)
    raw = {s: GR.subj(s) for s in trs + tes}
    res = {"fold": fold, "level": level, "train": trs, "test": tes, "est": {}, "pair_scores": {}}
    frames = {}
    sc_b, _ = gg29.scaler(level, "W0T", fold)
    nc = sc_b.mean_.shape[0]
    xm = torch.load(f"{gg29.model_dir(level, 'canon_wp1', fold)}/m.pt", weights_only=False).eval()
    specs = [(f"DE-{L}", "DE", L) for L in SPANS] + [(f"X-k{'inf' if k is None else k}", "X", k) for k in KS]
    for lab, kind, par in specs:
        if kind == "DE":
            sc, _ = scaler(level, par, fold)
            m = torch.load(f"{model_dir(level, par, fold)}/m.pt", weights_only=False).eval()
            TR = {s: [dict(t, P=transform(t["P"], level, par)) for t in raw[s]] for s in trs + tes}
            Fe = {s: GR.feats("RT", TR[s], sc, m) for s in trs + tes}
        else:
            sc = sc_b
            TR = {s: [dict(t, P=gg29.base(t["P"], level)) for t in raw[s]] for s in trs + tes}
            Fe = {s: [truncated(xm, (t["P"] - sc.mean_) / sc.scale_, par) for t in TR[s]] for s in trs + tes}
        Xs = np.concatenate([Fe[s][i][G.scored(t, "R", G.DECISION)] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        Xp = np.concatenate([Fe[s][i][G.scored(t, "R", G.DECISION) - 1] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        Zarg = np.concatenate([((t["P"] - sc.mean_) / sc.scale_)[G.scored(t, "R", G.DECISION)][:, :nc] for s in trs for t in TR[s]]).astype(np.float64)
        est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0), select="harmonic")
        est.fit(Xs, Xp, Z=Zarg)
        res["pair_scores"][lab] = est.projector.pair_scores_
        ph = {s: [est.track(*est.raw_phase(x.astype(np.float64))) for x in Fe[s]] for s in trs + tes}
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
            if lab == "DE-0":
                frames[f"{s}|grp"] = g
                frames[f"{s}|trial"] = np.concatenate([np.full(len(i), j, np.int32) for j, i in enumerate(idx)])
                frames[f"{s}|frame"] = np.concatenate(idx).astype(np.int32)
        del Fe, TR
        print(" ", lab, round(time.time() - t0), "s", flush=True)
    np.savez_compressed(f"{OUT}/{tag}.npz", **frames)
    json.dump(res, open(f_out + ".tmp", "w"), indent=1); os.replace(f_out + ".tmp", f_out)
    print(tag, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    os.environ["TQDM_DISABLE"] = "1"
    torch.set_num_threads(int(os.environ.get("GG27_THREADS", "2")))
    if sys.argv[1] == "train":
        dl = time.time() + float(sys.argv[2])
        for job in sys.argv[3:]:
            lv, L, fo = job.split(":")
            assert lv in LEVELS, (lv, GR.INPUT)
            st = train(lv, int(L), int(fo), dl); print(job, st, flush=True)
            if st == "partial":
                break
    elif sys.argv[1] == "eval":
        lv = sys.argv[2]; assert lv in LEVELS
        for a in sys.argv[3:]:
            evaluate(lv, int(a))
