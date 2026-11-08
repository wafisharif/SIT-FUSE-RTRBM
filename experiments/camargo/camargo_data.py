import glob
import os
import re
import numpy as np
from scipy.signal import resample_poly

NPZ = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/data/camargo_npz"
T = 30
SRC_HZ, DST_HZ = 200, 60
UP, DOWN = 3, 10
MODES = ["treadmill", "levelground", "ramp", "stair"]
STEADY_LABELS = {"walk", "rampascent", "rampdescent", "stairascent", "stairdescent"}
STATIC_STD_DEG = 1.0


def parse(name):
    mode, stem = name.split("__", 1)
    stem = stem.lower()
    out = dict(mode=mode, incline=-1, height=-1, lspeed=-1)
    if mode == "ramp":
        out["incline"] = int(re.match(r"ramp_(\d)_", stem).group(1))
    elif mode == "stair":
        out["height"] = int(re.match(r"stair_(\d)_", stem).group(1))
    elif mode == "levelground":
        out["lspeed"] = {"slow": 0, "normal": 1, "fast": 2}[re.match(r"levelground_c?c?w_(\w+?)_", stem).group(1)]
    return out


def load_trial(path):
    d = np.load(path, allow_pickle=True)
    ik = resample_poly(d["ik"].astype(np.float64), UP, DOWN, axis=0).astype(np.float32)
    imu = resample_poly(d["imu"].astype(np.float64), UP, DOWN, axis=0).astype(np.float32)
    n = len(ik)
    src_idx = np.minimum(np.round(np.arange(n) * DOWN / UP).astype(int), len(d["label"]) - 1)
    lab = d["label"][src_idx]
    spd = d["speed"][src_idx].astype(np.float32)
    return ik, imu, lab, spd


def windows_for_subject(subj, root=NPZ):
    rows, IK, IMU = [], [], []
    for f in sorted(glob.glob(os.path.join(root, subj, "*.npz"))):
        name = os.path.basename(f)[:-4]
        meta = parse(name)
        ik, imu, lab, spd = load_trial(f)
        for k in range(len(ik) // T):
            a, b = k * T, (k + 1) * T
            labs = set(lab[a:b].tolist())
            sp = spd[a:b]
            static = float(ik[a:b].std(0).mean()) < STATIC_STD_DEG
            trans = any("-" in x for x in labs)
            if meta["mode"] == "treadmill":
                steady = (not static) and np.nanmin(sp) >= 0.4 and (np.nanmax(sp) - np.nanmin(sp)) < 0.05
            else:
                steady = labs <= STEADY_LABELS and not static
            direction = -1
            if labs <= {"rampascent", "stairascent"}:
                direction = 1
            elif labs <= {"rampdescent", "stairdescent"}:
                direction = 0
            rows.append(dict(subject=subj, trial=name, k=k, mode=MODES.index(meta["mode"]), incline=meta["incline"],
                             height=meta["height"], lspeed=meta["lspeed"], direction=direction,
                             tspeed=float(np.nanmean(sp)) if meta["mode"] == "treadmill" else np.nan,
                             static=bool(static), steady=bool(steady), trans=bool(trans)))
            IK.append(ik[a:b])
            IMU.append(imu[a:b])
    return rows, np.stack(IK), np.stack(IMU)


def build_all(subjects, cache="/tmp/camargo_win.npz"):
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z["subjects"]) == list(subjects):
            return z["rows"].tolist(), z["ik"], z["imu"]
    rows, IK, IMU = [], [], []
    for s in subjects:
        r, a, b = windows_for_subject(s)
        rows += r
        IK.append(a)
        IMU.append(b)
    IK, IMU = np.concatenate(IK), np.concatenate(IMU)
    np.savez(cache, subjects=np.array(subjects), rows=np.array(rows, dtype=object), ik=IK, imu=IMU)
    return rows, IK, IMU
