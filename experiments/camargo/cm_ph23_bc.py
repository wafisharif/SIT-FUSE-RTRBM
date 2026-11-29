"""Batch 23 Parts B and C (PREREGISTRATION_23).
  B: IMU-only estimator (input IMU24 = S[:, 14:38]); configs X-IMU = RT|jpca|pll2, LIN-IMU = LIN|jpca|pll2, X-IMU-w0 = RT0|jpca|pll2
  C: slower loops on P14: RT|jpca|pll0.5, RT|jpca|pll1 (reported only)
Per split: plane on the 5 training subjects, calibration on their tracked phases, scores for the 4 development held-out
subjects (dev) and AB15-AB30 (conf). Library UnsupervisedPhaseEstimator throughout.
usage: python3 cm_ph23_bc.py B|C SEED...   ->  ph23/<part>_s<seed>.json ;  python3 cm_ph23_bc.py aogyro"""
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, f"{REPO}/src")
import cm_lf_data as D
import cm_lf_est as E
import cm_lf_run as LR
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator

OUT = f"{HERE}/ph23"
PARTS = {"B": dict(inp="IMU24", cfgs={"X-IMU": "RT|jpca|pll2", "LIN-IMU": "LIN|jpca|pll2", "X-IMU-w0": "RT0|jpca|pll2"}),
         "C": dict(inp="P14", cfgs={"X-pll0.5": "RT|jpca|pll0.5", "X-pll1": "RT|jpca|pll1", "X-pll2": "RT|jpca|pll2"})}
# PREREGISTRATION_26 development: dominant vs harmonic plane selection on three inputs
for _inp in ("P14", "R3", "IMU24"):
    PARTS[f"H_{_inp}"] = dict(inp=_inp, cfgs={"X-dom": "RT|jpca|pll2", "X-harm": "RT|jpca|pll2|harmonic"})
R3_COLS = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")


def imu_trials(subj):
    """IMU (60 Hz, 24 channels) for every trial of subj, same order as cm_lf_data.subject (cached under data/)."""
    f = f"{D.CACHE}/imu_{subj}.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    import glob
    out = []
    for fn, tr in zip(sorted(glob.glob(os.path.join(D.C.NPZ, subj, "*.npz"))), D.subject(subj)):
        assert os.path.basename(fn)[:-4] == tr["trial"]
        _, imu, _, _ = D.C.load_trial(fn)
        assert len(imu) == len(tr["P"])
        out.append(imu.astype(np.float32))
    pickle.dump(out, open(f + ".tmp", "wb"), protocol=4); os.replace(f + ".tmp", f)
    return out


def raw_input(inp, subj, sc):
    if inp == "R3":
        import cm_split as S
        cols = S.global_data()[3]; idx = [cols.index(c) for c in R3_COLS]
        return [((t["P"] - sc.mean_[:14]) / sc.scale_[:14]).astype(np.float32)[:, idx] for t in D.subject(subj)]
    if inp == "P14":
        return [((t["P"] - sc.mean_[:14]) / sc.scale_[:14]).astype(np.float32) for t in D.subject(subj)]
    return [((x - sc.mean_[14:38]) / sc.scale_[14:38]).astype(np.float32) for x in imu_trials(subj)]


def feats(kind, Zs, model, batch=16):
    if kind == "LIN":
        return [np.concatenate([z, np.vstack([np.zeros((1, z.shape[1]), np.float32), np.diff(z, axis=0)])], 1) for z in Zs]
    import torch
    out = [None] * len(Zs); order = np.argsort([len(z) for z in Zs])
    for b in range(0, len(order), batch):
        ids = order[b:b + batch]; L = max(len(Zs[i]) for i in ids)
        x = np.zeros((len(ids), L, Zs[ids[0]].shape[1]), np.float32)
        for j, i in enumerate(ids):
            x[j, :len(Zs[i])] = Zs[i]
        with torch.no_grad():
            h = model.forward(torch.as_tensor(x)).numpy()
        for j, i in enumerate(ids):
            out[i] = h[j, :len(Zs[i])]
    return out


def run(part, seed):
    import torch
    import cm_rep  # noqa
    import cm_split as S
    torch.set_num_threads(2)
    f_out = f"{OUT}/{part}_s{seed}.json"
    if os.path.exists(f_out):
        return
    t0 = time.time(); P = PARTS[part]; inp = P["inp"]
    sp = S.get_split(seed, "S" if inp == "IMU24" else "P"); sc = sp["sc"]
    tr_subj = [S.SUBJECTS[i] for i in sp["tr_subj"]]
    held = [S.SUBJECTS[i] for i in list(sp["va_subj"]) + list(sp["te_subj"])]
    mdir = {"IMU24": "IMU24_all", "R3": "R3_all"}.get(inp, "P_all")
    models = {k: torch.load(f"{HERE}/runs/{mdir}/{n}_s{seed}/m.pt", weights_only=False).eval()
              for k, n in (("RT", "canon_wp1"), ("RT0", "w0")) if any(c.startswith(k + "|") for c in P["cfgs"].values())}
    cache = {}

    def F(kind, s):
        if (kind, s) not in cache:
            v = feats(kind, raw_input(inp, s, sc), models.get(kind))
            if s in tr_subj:
                cache[(kind, s)] = v
            return v
        return cache[(kind, s)]
    res = {"part": part, "seed": seed, "tr_subj": tr_subj, "held": held, "est": {}}
    for lab, cfg in P["cfgs"].items():
        parts_ = cfg.split("|"); k, pl, tn = parts_[:3]; sel = parts_[3] if len(parts_) > 3 else "dominant"
        est = UnsupervisedPhaseEstimator(plane=pl, tracker=dict(wn=float(tn[3:])), select=sel)
        Xs, Xp, Zs = [], [], []
        for s in tr_subj:
            Fs = F(k, s); Rw = raw_input(inp, s, sc) if (sel == "harmonic" and k != "LIN") else None
            for i, tr in enumerate(D.subject(s)):
                c = D.scored(tr, "R", D.DECISION)
                if len(c):
                    Xs.append(Fs[i][c].astype(np.float64)); Xp.append(Fs[i][c - 1].astype(np.float64))
                    if Rw is not None:
                        Zs.append(Rw[i][c].astype(np.float64))
        Xs, Xp = np.concatenate(Xs), np.concatenate(Xp)
        nC = Xs.shape[1] // 2
        Zarg = None
        if sel == "harmonic":
            Zarg = np.concatenate(Zs) if k != "LIN" else Xs[:, :nC]
        est.fit(Xs, Xp, scale=np.r_[np.ones(nC), Xs[:, nC:].std(0)] if k == "LIN" else None, Z=Zarg)
        res.setdefault("pair_scores", {})[lab] = est.projector.pair_scores_
        del Xs, Xp, Zs

        def phases(s, decision, calibrated):
            Fs = F(k, s); P_, Y_, G_ = [], [], []
            for i, tr in enumerate(D.subject(s)):
                c = D.scored(tr, "R", D.DECISION if decision else None)
                if len(c):
                    Fi = Fs[i].astype(np.float64)
                    ph = est.phase_trial(Fi) if calibrated else est.track(*est.raw_phase(Fi))
                    P_.append(ph[c]); Y_.append(tr["phR"][c]); G_.append(tr["grp"][c])
            return np.concatenate(P_), np.concatenate(Y_), np.concatenate(G_)
        trp = [phases(s, True, False) for s in tr_subj]
        est.calibrate(np.concatenate([x[0] for x in trp]), np.concatenate([x[1] for x in trp]))
        res["est"][lab] = {"_cal": [int(est.sign), float(est.offset)], "_cfg": cfg}
        for s in held + D.CONF:
            p, y, g = phases(s, False, True)
            res["est"][lab][s] = LR.summarize(E.circ_err_pct(p, y), g)
    json.dump(res, open(f_out + ".tmp", "w"), indent=1); os.replace(f_out + ".tmp", f_out)
    print(part, "seed", seed, "done", round(time.time() - t0), "s", flush=True)


def aogyro():
    """AO on standardised thigh_Gyro_Z (IMU column 17), frozen gains; calibration pooled over AB06-AB14 (reported only)."""
    f = f"{OUT}/aogyro.json"
    if os.path.exists(f):
        return
    j = 17
    xs = np.concatenate([x[:, j] for s in D.DEV for x in imu_trials(s)]).astype(np.float64)
    mu, sd = xs.mean(), xs.std()
    ps, fts = {}, {}
    for s in D.DEV + D.CONF:
        fts[s] = LR.frame_table(s)
        ps[s] = np.concatenate([E.ao((x[:, j] - mu) / sd, 4.0, 2.0)[0][LR.cand(tr)] for x, tr in zip(imu_trials(s), D.subject(s))])
    m = {s: LR.mask(fts[s], "R", True) for s in D.DEV}
    sg, dl = E.calibrate(np.concatenate([ps[s][m[s]] for s in D.DEV]), np.concatenate([fts[s]["phR"][m[s]] for s in D.DEV]))
    out = {"cal": [int(sg), float(dl)], "mean": mu, "sd": sd, "est": {}}
    for s in D.DEV + D.CONF:
        mm = LR.mask(fts[s], "R", False)
        out["est"][s] = LR.summarize(E.circ_err_pct(E.apply_cal(ps[s][mm], sg, dl), fts[s]["phR"][mm]), fts[s]["grp"][mm])
    json.dump(out, open(f, "w"), indent=1)
    print("aogyro done")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "aogyro":
        aogyro()
    else:
        for a in sys.argv[2:]:
            run(sys.argv[1], int(a))
