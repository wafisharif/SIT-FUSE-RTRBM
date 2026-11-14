"""Study E data prep (notes/PREREGISTRATION_imu_cohort2.md). Converts Bailey 2021 IMU-driven (OpenSense) inverse-kinematics .mot files to data/bailey2021_npy/{session}.npy + metadata.json
(same layout as data/imu_full). Rules fixed BEFORE any model was run (label-free, outcome-free):
 - conditions: slow (70% preferred), normal (100%), fast (130%); arm-swing conditions (activeArm/inactiveArm) excluded
 - drop 'time', pelvis translations, and every channel whose pooled std over all included files (after dropping the first 300 frames = 5 s) is < 1.0 degree
 - drop the first 300 frames of every trial (start-up transient); data are already 60 Hz
 - truncated/partial files are rejected (every row must have the header's column count) """
import os, glob, json, re, sys, numpy as np
SRC = "data/bailey2021_x"; DST = "data/bailey2021_npy"; os.makedirs(DST, exist_ok=True)
SPEED = {"slow": 0.7, "normal": 1.0, "fast": 1.3}; fs = sorted(glob.glob(f"{SRC}/P*/IMU/tr*_*/*.mot")); X = {}; cols0 = None
for f in fs:
    m = re.search(r"/(P\d+)/IMU/tr\d+_(slow|normal|fast)/", f)
    if not m: continue
    L = open(f).read().split("\n"); i = [k for k, l in enumerate(L) if l.startswith("endheader")][0]; cols = L[i + 1].split("\t"); rows = [r.split("\t") for r in L[i + 2:] if r.strip()]
    if any(len(r) != len(cols) for r in rows): sys.exit(f"TRUNCATED/RAGGED FILE: {f}")
    assert "inDegrees=yes" in "\n".join(L[:i]), f
    a = np.array(rows, dtype=np.float64); cols0 = cols0 or cols; assert cols == cols0, f; X[(m.group(1), m.group(2))] = a[300:]
pool = np.concatenate(list(X.values())); sd = pool.std(0)
keep = [j for j, c in enumerate(cols0) if c != "time" and not c.startswith("pelvis_t") or c in ("pelvis_tilt",)]
keep = [j for j in keep if sd[j] >= 1.0]; names = [cols0[j] for j in keep]; print(len(names), "channels:", names)
meta = {}
for (p, c), a in sorted(X.items()):
    nm = f"BAI_{p}_{c}"; np.save(f"{DST}/{nm}.npy", a[:, keep].astype(np.float32)); meta[nm] = {"subject": p, "speed": str(SPEED[c]), "frame_rate_hz": 60.0, "n_frames": int(len(a)), "n_channels": len(keep)}
json.dump({"sessions": meta, "channels": names, "rule": "sd>=1deg pooled; no translations; first 300 frames dropped; slow/normal/fast only"}, open(f"{DST}/metadata.json", "w"), indent=1)
print(len(meta), "sessions;", sorted({v["subject"] for v in meta.values()}))
