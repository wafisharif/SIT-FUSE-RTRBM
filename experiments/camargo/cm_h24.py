"""Batch 8 H24 (PREREGISTRATION_8_phase_followup.md): time course of the recurrence benefit for phase decoding.
usage: [INP=P|S] python cm_h24.py -> h24[_S].json (resumable per split seed)"""
import json
import os
import sys
import time

import numpy as np
import torch

import cm_h21 as H
import cm_split as S
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

T = H.T
INP = H.INP
OUT = f"{H.HERE}/h24.json" if INP == "P" else f"{H.HERE}/h24_{INP}.json"
TS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29]
MODELS = ["canon_wp1", "w0", "canon"]


def frame_phase(df, ok_window, t):
    """phase (0-100) at frame t of each window (valid only where the window-span rule holds)."""
    ph = np.full(len(df), np.nan, np.float32)
    for i, (subj, trial, k) in enumerate(zip(df.subject.values, df.trial.values, df.k.values)):
        if not ok_window[i]:
            continue
        p = H.trial_phase(subj, trial)
        src = min(int(round((k * T + t) * 10 / 3)), len(p) - 1)
        ph[i] = p[src]
    return ph


def hidden_at(m, Z, ts, n=2048):
    out = []
    with torch.no_grad():
        for s in range(0, len(Z), n):
            out.append(m.forward(torch.as_tensor(Z[s:s + n]))[:, ts, :].numpy())
    return np.concatenate(out).astype(np.float32)  # N x len(ts) x 64


def r2_sc(Xtr, Ytr, Xte, Yte):
    sc = StandardScaler().fit(Xtr)
    pred = Ridge(alpha=1.0).fit(sc.transform(Xtr), Ytr).predict(sc.transform(Xte))
    return float(np.mean([r2_score(Yte[:, j], pred[:, j]) for j in range(2)]))


def one_seed(seed):
    sp = S.get_split(seed, INP, None)
    df, Z = sp["df"], sp["Z"]
    _, ok = H.phase_table(df)
    steady = df.steady.values & ~df.trans.values & ok
    sid = df.subj_i.values
    tr = np.where(steady & np.isin(sid, sp["tr_subj"]))[0][::2]
    te = np.where(steady & np.isin(sid, sp["te_subj"]))[0]
    Hs = {}
    for name in MODELS:
        m = torch.load(f"{H.RUNS}/{name}_s{seed}/m.pt", weights_only=False)
        m.eval()
        Hs[name] = hidden_at(m, Z, TS)
    res = {"n_train": int(len(tr)), "n_test": int(len(te)), "r2": {n: [] for n in MODELS}}
    for ti, t in enumerate(TS):
        ph = frame_phase(df, steady, t)
        ang = 2 * np.pi * ph / 100.0
        Y = np.stack([np.sin(ang), np.cos(ang)], 1)
        for name in MODELS:
            X = Hs[name][:, ti, :]
            res["r2"][name].append(r2_sc(X[tr], Y[tr], X[te], Y[te]))
    return res


if __name__ == "__main__":
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    t0 = time.time()
    for s in range(1, 11):
        if str(s) in out:
            continue
        if time.time() - t0 > 90:
            print("time budget; rerun")
            break
        out[str(s)] = one_seed(s)
        json.dump(out, open(OUT + ".tmp", "w"))
        os.replace(OUT + ".tmp", OUT)
        print("seed", s, round(time.time() - t0), "s", flush=True)
