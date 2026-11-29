"""Batch 21 (PREREGISTRATION_21): whole-trial 60 Hz streams with right/left phase, condition groups and scoring masks.

Per trial: theta (right hip flexion, degrees), P (14 raw joint-angle channels, cm_split.DROP removed), phR / phL
(phase 0-100, NaN where the 200 Hz label sits in a zero run longer than 3 samples, rule of cm_stream.phase60),
grp (int8 condition group per frame, codes in GROUPS / -1 = never scored).
"""
import glob
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camargo_data as C
import cm_split as S

GCR = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/data/camargo_gcR"
GCL = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/data/camargo_gc"
CACHE = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/data/cm_lf_cache"
DEV = [f"AB{i:02d}" for i in range(6, 15)]
CONF = ["AB15", "AB16", "AB17", "AB18", "AB19", "AB20", "AB21", "AB23", "AB24", "AB25", "AB27", "AB28", "AB30"]
GROUPS = ["LG", "RA", "RD", "SA", "SD", "TR", "TU", "SS"]
DECISION = [0, 1, 2, 3, 4, 5]          # LG RA RD SA SD TR
LABEL2GROUP = {"walk": 0, "rampascent": 1, "rampdescent": 2, "stairascent": 3, "stairdescent": 4,
               "walk-rampascent": 5, "rampascent-walk": 5, "walk-rampdescent": 5, "rampdescent-walk": 5,
               "walk-stairascent": 5, "stairascent-walk": 5, "walk-stairdescent": 5, "stairdescent-walk": 5,
               "turn1": 6, "turn2": 6, "stand-walk": 7, "walk-stand": 7, "idle": -1, "stand": -1}
STEP, START = 5, 120


def phase60(p200, n):
    """same rule as cm_stream.phase60, applied to an arbitrary 200 Hz phase array."""
    if len(p200) == 0:
        return np.full(n, np.nan, np.float32)
    z0 = (p200 == 0).astype(np.int8)
    d = np.diff(np.r_[0, z0, 0])
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    bad = np.zeros(len(p200), bool)
    for a, b in zip(st, en):
        if b - a > 3:
            bad[a:b] = True
    idx = np.minimum(np.round(np.arange(n) * 10 / 3).astype(int), len(p200) - 1)
    out = p200[idx].astype(np.float32)
    out[bad[idx]] = np.nan
    return out


def subject(subj):
    """list of trial dicts for one subject (cached on disk under data/, which is git-ignored)."""
    f_c = f"{CACHE}/{subj}.pkl"
    if os.path.exists(f_c):
        with open(f_c, "rb") as fh:
            return pickle.load(fh)
    gr, gl = np.load(f"{GCR}/{subj}.npz"), np.load(f"{GCL}/{subj}.npz")
    out = []
    for f in sorted(glob.glob(os.path.join(C.NPZ, subj, "*.npz"))):
        name = os.path.basename(f)[:-4]
        cols = list(np.load(f, allow_pickle=True)["ik_cols"])
        keep = [i for i, c in enumerate(cols) if c not in S.DROP]
        ik, _, lab, _ = C.load_trial(f)
        n = len(ik)
        unknown = set(lab.tolist()) - set(LABEL2GROUP)
        assert not unknown, (subj, name, unknown)
        out.append(dict(subj=subj, trial=name, mode=C.parse(name)["mode"],
                        theta=ik[:, cols.index("hip_flexion_r")].astype(np.float64),
                        P=ik[:, keep].astype(np.float32),
                        phR=phase60(gr[name], n), phL=phase60(gl[name], n),
                        grp=np.array([LABEL2GROUP[x] for x in lab], np.int8)))
    os.makedirs(CACHE, exist_ok=True)
    with open(f_c + ".tmp", "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    os.replace(f_c + ".tmp", f_c)
    return out


def scored(tr, side="R", groups=None):
    """indices of scored frames: t % 5 == 0, t >= 120, finite phase of that side, group in `groups` (default: all 8)."""
    ph = tr["ph" + side]
    t = np.arange(len(ph))
    g = tr["grp"]
    ok = (t % STEP == 0) & (t >= START) & np.isfinite(ph) & (g >= 0)
    if groups is not None:
        ok &= np.isin(g, groups)
    return np.where(ok)[0]
