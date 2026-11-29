"""Gregg-lab continuously varying locomotion dataset (Reznick et al. 2021), Streaming.mat -> 60 Hz trial streams.
PREREGISTRATION_24 + Amendment 1. Per trial: P (G12 channels, deg), theta (right hip flexion), phR / phL (0-100, NaN
where not scorable), grp (LG RA RD SA SD TR LGs = 0..6, -1 none), gap (bool, inside a >3-sample zero gap).
Source path: env GREGG_MAT (default: the uploaded copy)."""
import os
import pickle

import numpy as np
from scipy.signal import resample_poly

MAT = os.environ.get("GREGG_MAT", "/sessions/gracious-tender-keller/mnt/uploads/Streaming.mat")
CACHE = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/data/gregg_cache"
SUBJ = [f"AB{i:02d}" for i in range(1, 11)]
FOLDS = [("AB01", "AB02"), ("AB03", "AB04"), ("AB05", "AB06"), ("AB07", "AB08"), ("AB09", "AB10")]
GROUPS = ["LG", "RA", "RD", "SA", "SD", "TR", "LGs"]
DECISION = [0, 1, 2, 3, 4, 5]
TREAD_GROUP = {"i0": 0, "i5": 1, "i10": 1, "d5": 2, "d10": 2}
JOINTS = ["RPelvisAngles", "LHipAngles", "RHipAngles", "LKneeAngles", "RKneeAngles", "LAnkleAngles", "RAnkleAngles"]
# G12: pelvis tilt, obliquity; L/R hip x,y,z; L/R knee x; L/R ankle x
G12 = [("RPelvisAngles", 0), ("RPelvisAngles", 1), ("LHipAngles", 0), ("LHipAngles", 1), ("LHipAngles", 2),
       ("RHipAngles", 0), ("RHipAngles", 1), ("RHipAngles", 2), ("LKneeAngles", 0), ("RKneeAngles", 0),
       ("LAnkleAngles", 0), ("RAnkleAngles", 0)]
G12_NAMES = [f"{j}[{c}]" for j, c in G12]
HIP_R = G12_NAMES.index("RHipAngles[0]")
STEP, START = 5, 120
SMIN, SMAX = 0.4, 2.5


def _str(f, ref):
    o = f[ref]
    return "".join(map(chr, o[()].ravel())) if o.attrs.get("MATLAB_class") == b"char" else None


def gaps100(X):
    """X: (n, 21) raw 100 Hz joint arrays; gap frame = any joint with all three components exactly 0."""
    return np.stack([np.all(X[:, 3 * k:3 * k + 3] == 0, axis=1) for k in range(len(JOINTS))], 1).any(1)


def interp_gaps(Y, gap):
    Y = Y.copy()
    if gap.all():
        return None
    idx = np.arange(len(Y))
    for c in range(Y.shape[1]):
        Y[gap, c] = np.interp(idx[gap], idx[~gap], Y[~gap, c])
    return Y


def long_gap_mask(gap, minlen=4):
    d = np.diff(np.r_[0, gap.astype(np.int8), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    bad = np.zeros(len(gap), bool)
    for a, b in zip(st, en):
        if b - a >= minlen:
            bad[a:b] = True
    return bad


def phase_from_strides(strides, n60):
    """strides: list of (start_frame, end_frame) 1-based 100 Hz; returns phase (0-100) at 60 Hz frames, NaN elsewhere."""
    t = np.arange(n60) / 60.0
    ph = np.full(n60, np.nan)
    for a, b in strides:
        ta, tb = (a - 1) / 100.0, (b - 1) / 100.0
        if not (SMIN <= tb - ta <= SMAX):
            continue
        m = (t >= ta) & (t < tb)
        ph[m] = 100.0 * (t[m] - ta) / (tb - ta)
    return ph


def load_subject(subj):
    f_c = f"{CACHE}/{subj}.pkl"
    if os.path.exists(f_c):
        return pickle.load(open(f_c, "rb"))
    import h5py
    f = h5py.File(MAT, "r"); S = f["Streaming"][subj]
    out, excluded = [], []
    for mode in ("Tread", "Stair"):
        for tn in S[mode].keys():
            tr = S[mode][tn]; ja = tr["jointAngles"]
            if any(j not in ja.keys() for j in JOINTS):
                excluded.append((mode, tn)); continue
            raw = np.concatenate([ja[j][()].T for j in JOINTS], 1).astype(np.float64)    # (n100, 21)
            gap = gaps100(raw)
            cols = [3 * JOINTS.index(j) + c for j, c in G12]
            Xi = interp_gaps(raw[:, cols], gap)
            if Xi is None:
                excluded.append((mode, tn)); continue
            X60 = resample_poly(Xi, 3, 5, axis=0)
            n60 = len(X60)
            g60 = long_gap_mask(gap)[np.minimum(np.round(np.arange(n60) * 5 / 3).astype(int), len(gap) - 1)]
            ev = tr["events"]
            grp = np.full(n60, -1, np.int8)
            if mode == "Tread":
                rhs = ev["RHS"][()].ravel(); lhs = ev["LHS"][()].ravel()
                phR = phase_from_strides(list(zip(rhs[:-1], rhs[1:])), n60)
                phL = phase_from_strides(list(zip(lhs[:-1], lhs[1:])), n60)
                grp[np.isfinite(phR)] = TREAD_GROUP[tn]
                incl = tn
            else:
                nid = "".join(map(chr, ev["newID"][()].ravel())); desc = nid.startswith("in"); incl = nid
                cp = ev["cutPoints"][()]
                Rs, Ls, labs = [], [], []
                for j in range(cp.shape[1]):
                    lab, leg = _str(f, cp[0, j]), _str(f, cp[1, j])
                    if lab is None or leg is None:
                        continue
                    fr = np.asarray(f[cp[2, j]][()]).ravel()
                    (Rs if leg == "R" else Ls).append((fr[0], fr[1]))
                    if leg == "R":
                        labs.append(lab)
                phR = np.full(n60, np.nan); t = np.arange(n60) / 60.0
                for (a, b), lab in zip(Rs, labs):
                    p = phase_from_strides([(a, b)], n60); m = np.isfinite(p)
                    phR[m] = p[m]
                    g = 5 if lab in ("w2s", "s2w") else (4 if desc else 3) if lab.startswith("s") else 6
                    grp[m] = g
                phL = phase_from_strides(Ls, n60)
            out.append(dict(subj=subj, trial=f"{mode}__{tn}", mode=mode, incl=incl, P=X60.astype(np.float32),
                            theta=X60[:, HIP_R].astype(np.float64), phR=phR, phL=phL, grp=grp, gap=g60))
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump((out, excluded), open(f_c + ".tmp", "wb"), protocol=4); os.replace(f_c + ".tmp", f_c)
    return out, excluded


def subject(subj):
    return load_subject(subj)[0]


def scored(tr, side="R", groups=None, start=START):
    ph = tr["ph" + side]; t = np.arange(len(ph))
    ok = (t % STEP == 0) & (t >= start) & np.isfinite(ph) & (tr["grp"] >= 0) & ~tr["gap"]
    if groups is not None:
        ok &= np.isin(tr["grp"], groups)
    return np.where(ok)[0]


def summarize(err, grp):
    out = {}
    for gi, g in enumerate(GROUPS):
        e = err[grp == gi]
        out[g] = [float(e.mean()), float(np.median(e)), int(len(e))] if len(e) else [None, None, 0]
    e = err[np.isin(grp, DECISION)]
    out["ALL"] = [float(e.mean()), float(np.median(e)), int(len(e))]
    return out
