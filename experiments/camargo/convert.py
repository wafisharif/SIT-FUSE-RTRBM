import argparse
import glob
import os
import re
import sys
import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatlabOpaque

IK_DROP = ("Header", "pelvis_tx", "pelvis_ty", "pelvis_tz")


def _read_subsystem(ss):
    from scipy.io.matlab._mio5 import MatFile5Reader
    import io
    raw = bytes(ss.ravel().tolist()) if ss.dtype != np.uint8 else ss.tobytes()
    body = raw[8:]
    order = "<" if ss[0, 2] == ord("I") else ">"
    header = b"\x00" * 116 + b"\x00" * 8 + (b"\x00\x01IM" if order == "<" else b"\x01\x00MI")
    return header, body


def load_table(path):
    from matio.matio5 import read_subsystem
    m = loadmat(path, spmatrix=False, mat_dtype=False)
    a = read_subsystem(m["__function_workspace__"], "<", False, True)
    arr = a[0, 0]["MCOS"][0]["arr"].ravel()
    data = names = None
    for c in arr[1:]:
        if isinstance(c, np.ndarray) and c.dtype == object and c.ndim == 2 and c.size > 0:
            first = np.asarray(c.ravel()[0])
            if first.dtype.kind in "fiu" and first.size > 1 and data is None:
                data = c
            elif names is None and (first.dtype.kind in "US" or first.dtype == object):
                names = c
    cols = [np.asarray(x).ravel() for x in data.ravel()]
    nm = [str(np.asarray(x).ravel()[0]) for x in names.ravel()]
    if len(cols) != len(nm):
        raise ValueError(f"{path}: {len(cols)} columns vs {len(nm)} names")
    return dict(zip(nm, cols))


def _valid(path):
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False


def label_codes(lab):
    return np.array([str(np.asarray(x).ravel()[0]) for x in lab])


def convert_trial(root, mode, name):
    ik = load_table(os.path.join(root, mode, "ik", name))
    imu = load_table(os.path.join(root, mode, "imu", name))
    cond = load_table(os.path.join(root, mode, "conditions", name))
    h = ik["Header"]
    ik_cols = [k for k in ik if k not in IK_DROP]
    imu_cols = [k for k in imu if k != "Header"]
    X_ik = np.stack([ik[k] for k in ik_cols], 1).astype(np.float32)
    ih = imu["Header"]
    X_imu = np.stack([np.interp(h, ih, imu[k]) for k in imu_cols], 1).astype(np.float32)
    out = dict(header=h.astype(np.float64), ik=X_ik, imu=X_imu,
               ik_cols=np.array(ik_cols), imu_cols=np.array(imu_cols))
    if "Label" in cond:
        ch = cond["Header"]
        lab = label_codes(cond["Label"])
        idx = np.clip(np.searchsorted(ch, h), 0, len(ch) - 1)
        out["label"] = lab[idx]
        out["speed"] = np.full(len(h), np.nan, np.float32)
    else:
        out["label"] = np.array(["walk"] * len(h))
        out["speed"] = np.interp(h, cond["Header"], cond["Speed"]).astype(np.float32)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--subjects", nargs="*", default=None)
    a = p.parse_args()
    n_ok = n_bad = 0
    for subj_dir in sorted(glob.glob(os.path.join(a.src, "AB*"))):
        subj = os.path.basename(subj_dir)
        if a.subjects and subj not in a.subjects:
            continue
        date = [d for d in os.listdir(subj_dir) if os.path.isdir(os.path.join(subj_dir, d))][0]
        root = os.path.join(subj_dir, date)
        os.makedirs(os.path.join(a.dst, subj), exist_ok=True)
        for mode in ("levelground", "ramp", "stair", "treadmill"):
            for f in sorted(glob.glob(os.path.join(root, mode, "conditions", "*.mat"))):
                name = os.path.basename(f)
                dst = os.path.join(a.dst, subj, f"{mode}__{name[:-4]}.npz")
                if os.path.exists(dst) and _valid(dst):
                    n_ok += 1
                    continue
                try:
                    np.savez_compressed(dst, **convert_trial(root, mode, name))
                    n_ok += 1
                except Exception as e:
                    n_bad += 1
                    print("FAILED", subj, mode, name, repr(e)[:150], flush=True)
        print(subj, "done", flush=True)
    print("converted", n_ok, "failed", n_bad)


if __name__ == "__main__":
    main()
