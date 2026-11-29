"""Batch 21 (PREREGISTRATION_21): right-leg gait phase (gcRight HeelStrike, 0-100 %) on the 200 Hz ik time base.
Output: data/camargo_gcR/<subject>.npz, one array per trial (same names as camargo_npz files); empty array when the
gcRight table is missing or its length differs from the ik header (same rule as cm_phase_prep.py for gcLeft).
usage: python3 cm_lf_prep.py budget_s   (resumable per subject)"""
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convert as C

RAW = "/sessions/gracious-tender-keller/mnt/Downloads/camargo"
NPZ = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/data/camargo_npz"
OUT = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/data/camargo_gcR"


def main(deadline):
    os.makedirs(OUT, exist_ok=True)
    for subj in sorted(os.listdir(NPZ)):
        dst = f"{OUT}/{subj}.npz"
        if os.path.exists(dst):
            continue
        date = [d for d in os.listdir(f"{RAW}/{subj}") if os.path.isdir(f"{RAW}/{subj}/{d}")][0]
        res, miss, badlen = {}, 0, 0
        for f in sorted(glob.glob(f"{NPZ}/{subj}/*.npz")):
            if time.time() > deadline:
                print(subj, "not finished (budget); rerun", flush=True)
                return
            name = os.path.basename(f)[:-4]
            mode, stem = name.split("__", 1)
            g = f"{RAW}/{subj}/{date}/{mode}/gcRight/{stem}.mat"
            n = len(np.load(f, allow_pickle=True)["header"])
            if not os.path.exists(g):
                res[name] = np.zeros(0, np.float32); miss += 1
                continue
            ph = np.asarray(C.load_table(g)["HeelStrike"], np.float32)
            if len(ph) != n:
                res[name] = np.zeros(0, np.float32); badlen += 1
                continue
            res[name] = ph
        np.savez(dst + ".tmp.npz", **res)
        os.replace(dst + ".tmp.npz", dst)
        print(subj, "trials", len(res), "missing", miss, "length-mismatch", badlen, flush=True)


if __name__ == "__main__":
    main(time.time() + float(sys.argv[1]))
