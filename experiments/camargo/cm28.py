"""PREREGISTRATION_28 Part K: the single-channel pipeline (LIN-1) on right hip flexion, Camargo confirmation subjects.
Fit (plane + calibration) on the nine development subjects, score AB15-AB30 exactly as lf/base.json.
usage: python3 cm28.py -> k28/lin1.json"""
import json
import os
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

OUT = f"{HERE}/k28"
ST = json.load(open(f"{HERE}/lf/theta_stats.json"))


def feats(tr):
    """[z, dz] for one trial; z = right hip flexion standardised with the batch 21 development statistics."""
    z = (tr["theta"] - ST["mean"]) / ST["sd"]
    return np.stack([z, np.r_[0.0, np.diff(z)]], 1)


def fit():
    Xs, Xp = [], []
    for s in D.DEV:
        for tr in D.subject(s):
            c = D.scored(tr, "R", D.DECISION)
            if len(c):
                F = feats(tr); Xs.append(F[c]); Xp.append(F[c - 1])
    Xs, Xp = np.concatenate(Xs), np.concatenate(Xp)
    est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0), select="harmonic")
    est.fit(Xs, Xp, scale=np.r_[1.0, Xs[:, 1].std()], Z=Xs[:, :1])
    P_, Y_ = [], []
    for s in D.DEV:
        for tr in D.subject(s):
            c = D.scored(tr, "R", D.DECISION)
            if len(c):
                P_.append(est.track(*est.raw_phase(feats(tr)))[c]); Y_.append(tr["phR"][c])
    est.calibrate(np.concatenate(P_), np.concatenate(Y_))
    return est


def subject_phase(est, s):
    """calibrated phase at the candidate frames of cm_lf_run.frame_table (same order)."""
    return np.concatenate([est.phase_trial(feats(tr))[LR.cand(tr)] for tr in D.subject(s)])


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    est = fit()
    res = {"cal": [int(est.sign), float(est.offset)], "pair_scores": est.projector.pair_scores_,
           "theta_stats": ST, "est": {}}
    for s in D.CONF:
        ft = LR.frame_table(s); p = subject_phase(est, s)
        m = LR.mask(ft, "R", False)
        r = {"R": LR.summarize(E.circ_err_pct(p[m], ft["phR"][m]), ft["grp"][m])}
        sp = LR.first10_split(ft, LR.mask(ft, "R", True))
        if sp is not None:
            cal, ev = sp
            raw = np.mod(est.sign * (p - est.offset), 2 * np.pi)        # undo the global map (sign is +-1)
            _, d2 = E.calibrate(raw[cal], ft["phR"][cal], signs=(est.sign,))
            ev &= np.isfinite(ft["phR"])
            r["R_subjoff"] = LR.summarize(E.circ_err_pct(E.apply_cal(raw[ev], est.sign, d2), ft["phR"][ev]), ft["grp"][ev])
        res["est"][s] = r
        print(s, round(r["R"]["ALL"][0], 3) if False else "done", flush=True)
    json.dump(res, open(f"{OUT}/lin1.json", "w"), indent=1)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
