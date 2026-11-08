"""Build per-trial left-leg gait phase (0-100 %, heel-strike segmentation) on the 200 Hz ik time base.
Output: data/camargo_gc/<subject>.npz with one array per trial name (same names as camargo_npz files, without .npz).
Resumable per subject. Source: raw gcLeft tables (Downloads/camargo)."""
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
OUT = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/data/camargo_gc"


def main(deadline):
    for subj in sorted(os.listdir(NPZ)):
        dst = f"{OUT}/{subj}.npz"
        if os.path.exists(dst):
            continue
        date = [d for d in os.listdir(f"{RAW}/{subj}") if os.path.isdir(f"{RAW}/{subj}/{d}")][0]
        part = f"{OUT}/{subj}.partial.npy"
        res = np.load(part, allow_pickle=True).item() if os.path.exists(part) else {}
        files = sorted(glob.glob(f"{NPZ}/{subj}/*.npz"))
        for f in files:
            name = os.path.basename(f)[:-4]
            if name in res:
                continue
            if time.time() > deadline:
                np.save(part, res)
                print(subj, "partial", len(res), "/", len(files))
                return
            mode, stem = name.split("__", 1)
            g = f"{RAW}/{subj}/{date}/{mode}/gcLeft/{stem}.mat"
            n = len(np.load(f, allow_pickle=True)["header"])
            if not os.path.exists(g):
                res[name] = None
                continue
            t = C.load_table(g)
            ph = np.asarray(t["HeelStrike"], np.float32)
            res[name] = ph if len(ph) == n else None
        np.savez(dst, **{k: (v if v is not None else np.zeros(0, np.float32)) for k, v in res.items()})
        if os.path.exists(part):
            os.remove(part) if False else None
        print(subj, "done", sum(v is not None for v in res.values()), "/", len(res))


if __name__ == "__main__":
    main(time.time() + float(sys.argv[1]))
