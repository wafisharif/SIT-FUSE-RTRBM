"""Whole-trial (continuous 60 Hz) streams for the streaming / novelty studies (PREREGISTRATION_13, _14).

A stream is one trial, standardised with a split's training scaler. Frames are scored only inside 30-frame blocks that
pass the existing window rules (steady, not transition, not static, no artifact); phase labels follow cm_h21.
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camargo_data as C
import cm_h21 as H
import cm_rep_data as D
import cm_split as S

T = C.T
_RAW = {}


def _keep_cols(subj):
    f = sorted(os.listdir(os.path.join(C.NPZ, subj)))[0]
    cols = list(np.load(os.path.join(C.NPZ, subj, f), allow_pickle=True)["ik_cols"])
    return [i for i, c in enumerate(cols) if c not in S.DROP]


def phase60(subj, trial, n):
    """phase in percent at each of n 60 Hz frames; NaN where the 200 Hz label is in an invalid (zero-run) stretch."""
    p = H.trial_phase(subj, trial)
    if len(p) == 0:
        return np.full(n, np.nan, np.float32)
    z0 = (p == 0).astype(np.int8)
    d = np.diff(np.r_[0, z0, 0])
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    bad = np.zeros(len(p), bool)
    for a, b in zip(st, en):
        if b - a > 3:
            bad[a:b] = True
    idx = np.minimum(np.round(np.arange(n) * 10 / 3).astype(int), len(p) - 1)
    out = p[idx].astype(np.float32)
    out[bad[idx]] = np.nan
    return out


def load_raw(subj):
    """list of dicts (trial, mode, ik[n, nv] raw, phase[n]) for one subject; cached."""
    if subj in _RAW:
        return _RAW[subj]
    cache = f"/tmp/cm_stream_raw/{subj}.pkl"
    if os.path.exists(cache):
        import pickle
        with open(cache, "rb") as fh:
            _RAW[subj] = pickle.load(fh)
        return _RAW[subj]
    keep = _keep_cols(subj)
    out = []
    for f in sorted(glob.glob(os.path.join(C.NPZ, subj, "*.npz"))):
        name = os.path.basename(f)[:-4]
        meta = C.parse(name)
        ik, _, _, _ = C.load_trial(f)
        out.append(dict(subj=subj, trial=name, mode=C.MODES.index(meta["mode"]), ik=ik[:, keep],
                        ph=phase60(subj, name, len(ik))))
    _RAW[subj] = out
    import pickle
    os.makedirs("/tmp/cm_stream_raw", exist_ok=True)
    with open(cache + ".tmp", "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    os.replace(cache + ".tmp", cache)
    return out


_BF = {}


def block_flags(df, subj, trial, n):
    """per-frame booleans from the window table: block k covers frames kT..(k+1)T-1 (steady, not trans/static/bad)."""
    key = id(df)
    if key not in _BF:
        good = df.steady.values & ~df.trans.values & ~df.static.values & ~df.bad.values
        d = {}
        for s_, t_, k_, g_ in zip(df.subject.values, df.trial.values, df.k.values, good):
            if g_:
                d.setdefault((s_, t_), []).append(k_)
        _BF[key] = d
    ok = np.zeros(n, bool)
    for k in _BF[key].get((subj, trial), []):
        ok[k * T:(k + 1) * T] = True
    return ok


def streams(subjects, sc, df):
    """standardised streams with per-frame ok flags; df is the window table covering these subjects."""
    out = []
    for s in subjects:
        for r in load_raw(s):
            z = ((r["ik"] - sc.mean_) / sc.scale_).astype(np.float32)
            out.append(dict(subj=s, trial=r["trial"], mode=r["mode"], Z=z, ph=r["ph"],
                            ok=block_flags(df, s, r["trial"], len(z))))
    return out


def new_df():
    return D.new_global()[0]


def orig_df():
    return S.global_data()[0]


def padded_hidden(model, strs, batch=64, pick=None):
    """hidden probabilities of every stream (or of the frames pick[i]) through model.forward (zero padded at the end; padding never feeds earlier frames)."""
    import torch
    out = [None] * len(strs)
    order = np.argsort([len(s["Z"]) for s in strs])
    for b in range(0, len(order), batch):
        ids = order[b:b + batch]
        L = max(len(strs[i]["Z"]) for i in ids)
        x = np.zeros((len(ids), L, strs[ids[0]]["Z"].shape[1]), np.float32)
        for j, i in enumerate(ids):
            x[j, :len(strs[i]["Z"])] = strs[i]["Z"]
        with torch.no_grad():
            h = model.forward(torch.as_tensor(x)).numpy()
        for j, i in enumerate(ids):
            out[i] = h[j, :len(strs[i]["Z"])] if pick is None else h[j, pick[i]]
    return out
