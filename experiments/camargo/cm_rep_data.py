"""Windows for the 13 replication subjects (AB15-AB30), built with the same code and filters as the original nine."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camargo_data as C
import cm_split as S

NEW = ["AB15", "AB16", "AB17", "AB18", "AB19", "AB20", "AB21", "AB23", "AB24", "AB25", "AB27", "AB28", "AB30"]
CACHE = "/tmp/camargo_win_new.npz"
_G = {}


def new_global():
    if "g" in _G:
        return _G["g"]
    import pandas as pd
    import pickle
    fast = "/tmp/cm_global_new_fast.pkl"
    if os.path.exists(fast):
        with open(fast, "rb") as fh:
            _G["g"] = pickle.load(fh)
        return _G["g"]
    rows, IK, IMU = C.build_all(NEW, cache=CACHE)
    f0 = sorted(os.listdir(os.path.join(C.NPZ, S.SUBJECTS[0])))[0]
    cols0 = list(np.load(os.path.join(C.NPZ, S.SUBJECTS[0], f0), allow_pickle=True)["ik_cols"])
    for sj in NEW:
        f = sorted(os.listdir(os.path.join(C.NPZ, sj)))[0]
        assert list(np.load(os.path.join(C.NPZ, sj, f), allow_pickle=True)["ik_cols"]) == cols0, sj
    keep = [i for i, c in enumerate(cols0) if c not in S.DROP]
    df = pd.DataFrame(rows)
    df["subj_i"] = df["subject"].map({s: 100 + i for i, s in enumerate(NEW)})
    IKk = IK[:, :, keep]
    df["bad"] = (np.abs(IKk).max((1, 2)) > S.ARTIFACT_DEG) | (np.abs(np.diff(IKk, axis=1)).max((1, 2)) > S.JUMP_DEG)
    _G["g"] = (df, IKk, IMU)
    with open(fast + ".tmp", "wb") as fh:
        pickle.dump(_G["g"], fh, protocol=4)
    os.replace(fast + ".tmp", fast)
    return _G["g"]


def new_windows(inp, sc):
    """standardised non-static, non-artifact windows of the new subjects with the given (training-set) scaler."""
    df, IK, IMU = new_global()
    X = IK if inp == "P" else np.concatenate([IK, IMU], axis=2)
    nonstatic = np.where(~df["static"].values & ~df["bad"].values)[0]
    Z = ((X[nonstatic] - sc.mean_) / sc.scale_).astype(np.float32)
    return df.iloc[nonstatic].reset_index(drop=True), Z
