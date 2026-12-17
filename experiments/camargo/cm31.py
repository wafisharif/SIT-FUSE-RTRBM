"""PREREGISTRATION_31: X (RTRBM) vs delay-embedded encoders (DE-0, DE-10, DE-20) on fresh Camargo subjects.
Train on AB06-AB14 (P14, 60 Hz), fit plane and calibration on AB06-AB14, score AB15-AB30 exactly as lf/base.json.

usage:  python3 cm31.py train SECONDS ENC:SEED ...      (ENC in X, DE0, DE10, DE20; SEED in 0, 1, 2)
        python3 cm31.py eval ENC:SEED ... | LIN          (-> k31/eval_<ENC>_s<SEED>.json/.npz)
"""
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
import cm_lf_est as E
import cm_lf_run as LR
import cm_run as R
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator

OUT = f"{HERE}/k31"
T, CAP = 30, 400
MODES = ["levelground", "ramp", "stair", "treadmill"]
LAGS = {"X": None, "LIN": None, "DE0": (0, 0, 0), "DE10": (0, 5, 10), "DE20": (0, 10, 20)}
NC = 14


def transform(P, enc):
    P = np.asarray(P, np.float32)
    lags = LAGS[enc]
    if lags is None:
        return P
    n = len(P)
    return np.concatenate([P[np.maximum(np.arange(n) - L, 0)] for L in lags], 1).astype(np.float32)


def window_positions():
    """(subject, trial index, window k) kept for training: same for every encoder and seed."""
    rng = np.random.RandomState(1000); pos = []
    for s in D.DEV:
        trials = D.subject(s)
        for mode in MODES:
            ps = []
            for i, tr in enumerate(trials):
                if tr["mode"] != mode:
                    continue
                P = tr["P"]
                for k in range(len(P) // T):
                    w = P[k * T:(k + 1) * T]
                    if w.std(0).mean() < 1.0 or np.abs(w).max() > 120 or np.abs(np.diff(w, axis=0)).max() > 40:
                        continue
                    ps.append((s, i, k))
            if len(ps) > CAP:
                ps = [ps[j] for j in np.sort(rng.choice(len(ps), CAP, replace=False))]
            pos += ps
    return pos


def windows(enc):
    pos = window_positions()
    cache = {s: [transform(t["P"], enc) for t in D.subject(s)] for s in D.DEV}
    return np.stack([cache[s][i][k * T:(k + 1) * T] for s, i, k in pos]).astype(np.float32), pos


def scaler(enc):
    from sklearn.preprocessing import StandardScaler
    W, _ = windows("X" if enc == "LIN" else enc)
    return StandardScaler().fit(W.reshape(-1, W.shape[2])), W


def model_dir(enc, seed):
    return f"{OUT}/models/{enc}_s{seed}"


def train(enc, seed, deadline):
    out = model_dir(enc, seed)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"):
        return "done"
    sc, W = scaler(enc)
    Z = ((W - sc.mean_) / sc.scale_).astype(np.float32)
    va = Z[np.sort(np.random.RandomState(seed).choice(len(Z), max(1, len(Z) // 10), replace=False))]
    trd, vad = R.dset(Z[np.random.RandomState(seed).permutation(len(Z))]), R.dset(va)
    P, H = f"{out}/m.pt", f"{out}/h.json"
    zero = enc != "X"
    if os.path.exists(H):
        h = json.load(open(H)); m = torch.load(P, weights_only=False)
    else:
        torch.manual_seed(seed)
        m = R.V(n_visible=Z.shape[2], n_hidden=R.NH, learning_rate=0.3)
        if zero:
            with torch.no_grad():
                m.W_prime.zero_()
        h = {"epoch": 0, "train": [], "val": [], "sig": [], "n_windows": int(len(Z)), "enc": enc, "seed": seed, "lags": LAGS[enc],
             "zero_baseline": float((Z.astype(np.float64) ** 2).sum((1, 2)).mean())}
    for ep in range(h["epoch"], R.TOTAL):
        if time.time() > deadline:
            return "partial"
        torch.manual_seed(seed * 1000 + ep)
        m.sigma.requires_grad_(ep >= R.WARM)
        if zero:
            m.W_prime.requires_grad_(False)
        try:
            m.fit(trd, batch_size=R.BS, epochs=1)
        except RuntimeError as ex:
            json.dump({"enc": enc, "seed": seed, "diverged": True, "epoch": ep, "error": str(ex)[:120]}, open(f"{out}/done.json", "w"))
            return "diverged"
        with torch.no_grad():
            vm, _ = m.reconstruct(vad)
        h["epoch"] = ep + 1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.detach().mean()))
        torch.save(m, P + ".tmp"); os.replace(P + ".tmp", P)
        json.dump(h, open(H + ".tmp", "w")); os.replace(H + ".tmp", H)
    json.dump({"enc": enc, "seed": seed, "n_windows": h["n_windows"], "train_mse_final": h["train"][-1], "zero_baseline": h["zero_baseline"],
               "explained": 1 - h["train"][-1] / h["zero_baseline"], "wprime_absmax": float(m.W_prime.detach().abs().max())},
              open(f"{out}/done.json", "w"), indent=1)
    return "done"


def subject_feats(enc, s, sc, m, batch=16):
    """per-trial features of subject s (RBM hidden probabilities, or [z, dz] for LIN)."""
    trs = D.subject(s)
    Zs = [((transform(t["P"], enc) - sc.mean_) / sc.scale_).astype(np.float32) for t in trs]
    if enc == "LIN":
        return [np.concatenate([z, np.vstack([np.zeros((1, z.shape[1]), np.float32), np.diff(z, axis=0)])], 1) for z in Zs], Zs
    out = [None] * len(Zs); order = np.argsort([len(z) for z in Zs])
    for b in range(0, len(order), batch):
        ids = order[b:b + batch]; L = max(len(Zs[i]) for i in ids)
        x = np.zeros((len(ids), L, Zs[ids[0]].shape[1]), np.float32)
        for j, i in enumerate(ids):
            x[j, :len(Zs[i])] = Zs[i]
        with torch.no_grad():
            h = m.forward(torch.as_tensor(x)).numpy()
        for j, i in enumerate(ids):
            out[i] = h[j, :len(Zs[i])]
    return out, Zs


def evaluate(enc, seed=None):
    tag = "LIN" if enc == "LIN" else f"{enc}_s{seed}"
    f_out = f"{OUT}/eval_{tag}.json"
    if os.path.exists(f_out):
        return
    t0 = time.time()
    sc, _ = scaler(enc)
    m = None if enc == "LIN" else torch.load(f"{model_dir(enc, seed)}/m.pt", weights_only=False).eval()
    # pass 1: fit the plane on the development subjects' scored decision frames
    Xs, Xp, Zc = [], [], []
    for s in D.DEV:
        F, Zs = subject_feats(enc, s, sc, m)
        for tr, f, z in zip(D.subject(s), F, Zs):
            c = D.scored(tr, "R", D.DECISION)
            if len(c):
                Xs.append(f[c]); Xp.append(f[c - 1]); Zc.append(z[c][:, :NC])
    Xs, Xp, Zc = (np.concatenate(a).astype(np.float64) for a in (Xs, Xp, Zc))
    est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0), select="harmonic")
    nF = Xs.shape[1] // 2
    if enc == "LIN":
        est.fit(Xs, Xp, scale=np.r_[np.ones(nF), Xs[:, nF:].std(0)], Z=Xs[:, :nF])
    else:
        est.fit(Xs, Xp, Z=Zc)
    del Xs, Xp, Zc
    # pass 2: calibrate on the development subjects, score the confirmation subjects
    P_, Y_ = [], []
    for s in D.DEV:
        F, _ = subject_feats(enc, s, sc, m)
        for tr, f in zip(D.subject(s), F):
            c = D.scored(tr, "R", D.DECISION)
            if len(c):
                P_.append(est.track(*est.raw_phase(f.astype(np.float64)))[c]); Y_.append(tr["phR"][c])
    est.calibrate(np.concatenate(P_), np.concatenate(Y_))
    res = {"enc": enc, "seed": seed, "cal": [int(est.sign), float(est.offset)], "pair_scores": est.projector.pair_scores_, "est": {}}
    frames = {}
    for s in D.CONF:
        F, _ = subject_feats(enc, s, sc, m)
        ps, tri, frm = [], [], []
        for i, (tr, f) in enumerate(zip(D.subject(s), F)):
            c = LR.cand(tr)
            ps.append(est.phase_trial(f.astype(np.float64))[c]); tri.append(np.full(len(c), i, np.int32)); frm.append(c.astype(np.int32))
        p, tri, frm = np.concatenate(ps), np.concatenate(tri), np.concatenate(frm)
        ft = LR.frame_table(s); mk = LR.mask(ft, "R", False)
        assert np.array_equal(ft["tri"], tri) and np.array_equal(ft["t"], frm)
        e = E.circ_err_pct(p[mk], ft["phR"][mk])
        res["est"][s] = {"R": LR.summarize(e, ft["grp"][mk])}
        frames[f"{s}|err"] = e.astype(np.float32); frames[f"{s}|grp"] = ft["grp"][mk]; frames[f"{s}|trial"] = tri[mk]; frames[f"{s}|frame"] = frm[mk]
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f"{OUT}/eval_{tag}.npz", **frames)
    json.dump(res, open(f_out + ".tmp", "w"), indent=1); os.replace(f_out + ".tmp", f_out)
    print("eval", tag, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    os.environ["TQDM_DISABLE"] = "1"
    torch.set_num_threads(int(os.environ.get("GG27_THREADS", "1")))
    if sys.argv[1] == "train":
        dl = time.time() + float(sys.argv[2])
        for job in sys.argv[3:]:
            enc, sd = job.split(":")
            st = train(enc, int(sd), dl); print(job, st, flush=True)
            if st == "partial":
                break
    elif sys.argv[1] == "eval":
        for job in sys.argv[2:]:
            if job == "LIN":
                evaluate("LIN")
            else:
                enc, sd = job.split(":"); evaluate(enc, int(sd))
