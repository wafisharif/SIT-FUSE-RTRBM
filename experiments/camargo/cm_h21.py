"""Batch 7 (PREREGISTRATION_7_phase.md): gait-phase decoding. Resumable per split seed.
usage: python cm_h21.py [seeds...]   -> h21.json"""
import json
import logging
import os
import sys
import time

import numpy as np
import torch

logging.disable(logging.CRITICAL)
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
HERE = f"{REPO}/experiments/camargo"
for p in (REPO, f"{REPO}/experiments/signfix_rerun", HERE):
    sys.path.insert(0, p)
import camargo_data as C
import cm_split as S
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

T = C.T
GC = f"{REPO}/data/camargo_gc"
INP = os.environ.get("INP", "P")
RUNS = f"{HERE}/runs/{INP}_all"
OUT = f"{HERE}/h21.json" if INP == "P" else f"{HERE}/h21_{INP}.json"
RBMS = ["canon_wp1", "w0", "canon"]
BASES = ["pca_win", "mlp_ae", "gru_ae"]
_GC = {}


def trial_phase(subj, trial):
    if subj not in _GC:
        z = np.load(f"{GC}/{subj}.npz")
        _GC[subj] = {k: z[k] for k in z.files}
    return _GC[subj][trial]


def phase_table(df):
    """phase (0-100) at each window's last frame and validity over the window span; NaN/False when unavailable."""
    ph = np.full(len(df), np.nan, np.float32)
    ok = np.zeros(len(df), bool)
    cache = {}
    for i, (subj, trial, k) in enumerate(zip(df.subject.values, df.trial.values, df.k.values)):
        key = (subj, trial)
        if key not in cache:
            p = trial_phase(subj, trial)
            if len(p) == 0:
                cache[key] = None
            else:
                z0 = (p == 0).astype(np.int8)
                d = np.diff(np.r_[0, z0, 0])
                st, en = np.where(d == 1)[0], np.where(d == -1)[0]
                bad = np.zeros(len(p), np.int32)
                for a, b in zip(st, en):
                    if b - a > 3:
                        bad[a:b] = 1
                cache[key] = (p, np.r_[0, np.cumsum(bad)])
        c = cache[key]
        if c is None:
            continue
        p, cs = c
        a = int(round(k * T * 10 / 3))
        b = min(int(round(((k + 1) * T - 1) * 10 / 3)), len(p) - 1)
        if b >= len(p) or a > b:
            continue
        if cs[b + 1] - cs[a] == 0:
            ph[i] = p[b]
            ok[i] = True
    return ph, ok


def last_hidden(m, Z, n=2048):
    out = []
    with torch.no_grad():
        for s in range(0, len(Z), n):
            out.append(m.forward(torch.as_tensor(Z[s:s + n]))[:, -1, :].numpy())
    return np.concatenate(out).astype(np.float32)


def circ_mae(pred, y_ang):
    a = np.arctan2(pred[:, 0], pred[:, 1])
    d = np.angle(np.exp(1j * (a - y_ang)))
    return float(np.degrees(np.abs(d)).mean())


def probe(Xtr, Ytr, Xte, Yte, ang_te, rf=False):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    mdl = RandomForestRegressor(40, min_samples_leaf=3, n_jobs=2, random_state=0) if rf else Ridge(alpha=1.0)
    pred = mdl.fit(A, Ytr).predict(B)
    r2 = float(np.mean([r2_score(Yte[:, j], pred[:, j]) for j in range(2)]))
    return r2, circ_mae(pred, ang_te)


def one_seed(seed, rf):
    sp = S.get_split(seed, INP, None)
    df, Z = sp["df"], sp["Z"]
    ph, ok = phase_table(df)
    ang = 2 * np.pi * ph / 100.0
    Y = np.stack([np.sin(ang), np.cos(ang)], 1)
    steady = df.steady.values & ~df.trans.values & ok
    sid = df.subj_i.values
    mode = df["mode"].values
    tr = steady & np.isin(sid, sp["tr_subj"])
    te = steady & np.isin(sid, sp["te_subj"])
    trL = np.where(tr)[0][::2]
    teA = np.where(te)[0]
    trLT = np.where(tr & np.isin(mode, [0, 1]))[0][::2]
    teRS = np.where(te & np.isin(mode, [2, 3]))[0]
    emb = {}
    for name in RBMS:
        m = torch.load(f"{RUNS}/{name}_s{seed}/m.pt", weights_only=False)
        m.eval()
        emb[f"{name}:last"] = last_hidden(m, Z)
        emb[f"{name}:mean"] = np.load(f"{RUNS}/{name}_s{seed}/emb.npy").astype(np.float32)
    for name in BASES:
        emb[name] = np.load(f"{RUNS}/{name}_s{seed}/emb.npy").astype(np.float32)
    emb["raw_last_frame"] = Z[:, -1, :]
    emb["raw_window"] = Z.reshape(len(Z), -1)
    res = {"n_train": int(len(trL)), "n_test": int(len(teA)), "n_train_lt": int(len(trLT)), "n_test_rs": int(len(teRS)),
           "sub": {"tr": [int(x) for x in sp["tr_subj"]], "te": [int(x) for x in sp["te_subj"]]}, "emb": {}}
    for name, X in emb.items():
        r = {}
        r["all_r2"], r["all_mae"] = probe(X[trL], Y[trL], X[teA], Y[teA], ang[teA])
        if len(trLT) and len(teRS):
            r["cross_r2"], r["cross_mae"] = probe(X[trLT], Y[trLT], X[teRS], Y[teRS], ang[teRS])
        for md, mn in enumerate(C.MODES):
            ix = teA[mode[teA] == md]
            if len(ix) > 50:
                r[f"mode_{mn}_r2"], _ = probe(X[trL], Y[trL], X[ix], Y[ix], ang[ix])
        if rf and name in ("canon_wp1:last", "w0:last", "pca_win", "gru_ae"):
            r["rf_all_r2"], r["rf_all_mae"] = probe(X[trL[::2]], Y[trL[::2]], X[teA], Y[teA], ang[teA], rf=True)
        res["emb"][name] = r
    return res


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1:]] or list(range(1, 11))
    rf = os.environ.get("RF", "0") == "1"
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    t0 = time.time()
    for s in seeds:
        if str(s) in out and (not rf or "rf_all_r2" in out[str(s)]["emb"]["w0:last"]):
            continue
        if time.time() - t0 > 100:
            print("time budget; rerun")
            break
        out[str(s)] = one_seed(s, rf)
        json.dump(out, open(OUT + ".tmp", "w"))
        os.replace(OUT + ".tmp", OUT)
        print("seed", s, "done", round(time.time() - t0), "s", flush=True)
