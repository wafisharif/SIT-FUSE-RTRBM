import os
import sys
import numpy as np
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camargo_data as C

SUBJECTS = [f"AB{i:02d}" for i in range(6, 15)]
CAP = 400
ARTIFACT_DEG = 120.0
JUMP_DEG = 40.0
DROP = ("pelvis_rotation", "mtp_angle_r", "mtp_angle_l", "lumbar_extension", "lumbar_bending", "lumbar_rotation")
_CACHE = {}


def global_data():
    if "g" not in _CACHE:
        import pandas as pd
        fast = "/tmp/cm_global_fast.pkl"
        if os.path.exists(fast):
            import pickle
            with open(fast, "rb") as fh:
                _CACHE["g"] = pickle.load(fh)
            return _CACHE["g"]
        rows, IK, IMU = C.build_all(SUBJECTS)
        cols = list(np.load(os.path.join(C.NPZ, SUBJECTS[0], sorted(os.listdir(os.path.join(C.NPZ, SUBJECTS[0])))[0]), allow_pickle=True)["ik_cols"])
        keep = [i for i, c in enumerate(cols) if c not in DROP]
        df = pd.DataFrame(rows)
        df["subj_i"] = df["subject"].map({s: i for i, s in enumerate(SUBJECTS)})
        IKk = IK[:, :, keep]
        df["bad"] = (np.abs(IKk).max((1, 2)) > ARTIFACT_DEG) | (np.abs(np.diff(IKk, axis=1)).max((1, 2)) > JUMP_DEG)
        _CACHE["g"] = (df, IK[:, :, keep], IMU, [cols[i] for i in keep])
        import pickle
        with open("/tmp/cm_global_fast.pkl.tmp", "wb") as fh:
            pickle.dump(_CACHE["g"], fh, protocol=4)
        os.replace("/tmp/cm_global_fast.pkl.tmp", "/tmp/cm_global_fast.pkl")
    return _CACHE["g"]


def subject_split(seed):
    perm = np.random.RandomState(seed).permutation(len(SUBJECTS))
    return list(perm[:5]), list(perm[5:7]), list(perm[7:])


def capped(df, subj_ids, seed, modes=None, cap=CAP):
    rng = np.random.RandomState(1000 + seed)
    sel = []
    for s in subj_ids:
        for m in range(4):
            if modes is not None and m not in modes:
                continue
            idx = np.where((df.subj_i.values == s) & (df["mode"].values == m) & (~df["static"].values) & (~df["bad"].values))[0]
            if len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            sel.append(np.sort(idx))
    return np.concatenate(sel)


def get_split(seed, inp="P", modes=None):
    if inp in ("V1", "V3", "V7", "V14", "V14s"):
        import cm_vel as V
        sp = get_split(seed, "P", modes)
        idx, shuf = V.KINDS[inp]
        st = V.fit_stats(sp["Z"][sp["tr"]], idx)
        sp = dict(sp)
        sp["Z"] = V.augment(sp["Z"], st, shuf, 777)
        sp["nv"] = sp["Z"].shape[2]
        sp["vel_stats"], sp["vel_shuffle"] = st, shuf
        return sp
    df, IK, IMU, cols = global_data()
    X = IK if inp == "P" else np.concatenate([IK, IMU], axis=2)
    tr_s, va_s, te_s = subject_split(seed)
    tr_idx = capped(df, tr_s, seed, modes)
    va_idx = capped(df, va_s, seed, modes)
    sc = StandardScaler().fit(X[tr_idx].reshape(-1, X.shape[2]))
    nonstatic = np.where(~df["static"].values & ~df["bad"].values)[0]
    Z = ((X[nonstatic] - sc.mean_) / sc.scale_).astype(np.float32)
    pos = {g: i for i, g in enumerate(nonstatic)}
    sub = df.iloc[nonstatic].reset_index(drop=True)
    return dict(df=sub, Z=Z, gidx=nonstatic,
                tr=np.array([pos[i] for i in tr_idx]), va=np.array([pos[i] for i in va_idx]),
                tr_subj=tr_s, va_subj=va_s, te_subj=te_s, nv=X.shape[2], sc=sc)
