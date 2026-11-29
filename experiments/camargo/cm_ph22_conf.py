"""Batch 22 confirmation (PREREGISTRATION_22). Uses the library UnsupervisedPhaseEstimator with the frozen choice.
Per split: fit plane on the 5 training subjects, calibrate on their tracked phases, then
  (a) re-score the split's 4 development held-out subjects and compare with the development file (must agree < 1e-6),
  (b) score AB15-AB30.
usage: python3 cm_ph22_conf.py SEED [SEED ...] -> ph22/conf_s<seed>.json"""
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
import cm_lf_run as LR
import cm_ph22_dev as DV
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator

OUT = f"{HERE}/ph22"


def build(cfg):
    k, pl, tn = cfg.split("|")
    trk = None if tn == "none" else dict(wn=float(tn[3:].rstrip("w")), weighted=tn.endswith("w"))
    return k, UnsupervisedPhaseEstimator(plane=pl, tracker=trk)


def run(seed):
    import torch
    import cm_rep  # noqa: F401
    import cm_split as S
    torch.set_num_threads(2)
    fr = json.load(open(f"{OUT}/frozen.json"))
    check_only = os.environ.get("CHECK_ONLY") == "1"
    conf = [] if check_only else D.CONF
    f_out = f"{OUT}/{'check' if check_only else 'conf'}_s{seed}.json"
    if os.path.exists(f_out):
        return
    t0 = time.time()
    inp = fr["input"]; ch = DV.channels(inp)
    sp = S.get_split(seed, "P"); sc = sp["sc"]
    tr_subj = [S.SUBJECTS[i] for i in sp["tr_subj"]]
    held = [S.SUBJECTS[i] for i in list(sp["va_subj"]) + list(sp["te_subj"])]
    models = {}
    for kind, name in (("RT", "canon_wp1"), ("RT0", "w0")):
        m = torch.load(DV.model_path(inp, name, seed), weights_only=False); m.eval(); models[kind] = m
    DV._FC.clear()
    cfgs = {"X": fr["X"], "LIN": fr["LIN"], "X_w0": fr["X_w0_reported"]}
    res = {"seed": seed, "tr_subj": tr_subj, "held": held, "frozen": cfgs, "est": {}, "dev_check": {}}
    dev = json.load(open(f"{OUT}/dev_{inp}_s{seed}.json"))
    for lab, cfg in cfgs.items():
        k, est = build(cfg)
        # fit: training-subject scored decision frames and one frame earlier
        Xs, Xp = [], []
        for s in tr_subj:
            F = DV.subject_feats(k, s, sc, ch, models.get(k))
            for i, tr in enumerate(D.subject(s)):
                c = DV.score_frames(tr, True)
                if len(c):
                    Xs.append(F[i][c].astype(np.float64)); Xp.append(F[i][c - 1].astype(np.float64))
        Xs, Xp = np.concatenate(Xs), np.concatenate(Xp)
        scale = None
        if k == "LIN":
            nC = len(ch); scale = np.r_[np.ones(nC), Xs[:, nC:].std(0)]
        est.fit(Xs, Xp, scale=scale)
        del Xs, Xp

        def tracked(s, side, decision, calibrated):
            F = DV.subject_feats(k, s, sc, ch, models.get(k), cache=s in tr_subj)
            P_, Y_, G_, T_, TR_ = [], [], [], [], []
            for i, tr in enumerate(D.subject(s)):
                c = D.scored(tr, side, D.DECISION if decision else None)
                if not len(c):
                    continue
                Fi = F[i].astype(np.float64)
                ph = est.phase_trial(Fi) if calibrated else est.track(*est.raw_phase(Fi))
                P_.append(ph[c]); Y_.append(tr["ph" + side][c]); G_.append(tr["grp"][c]); TR_.append(np.full(len(c), i))
            return np.concatenate(P_), np.concatenate(Y_), np.concatenate(G_), np.concatenate(TR_)
        out = {}
        for side in ("R", "L"):
            trp = [tracked(s, side, True, False) for s in tr_subj]
            est.calibrate(np.concatenate([x[0] for x in trp]), np.concatenate([x[1] for x in trp]))
            out[side] = [int(est.sign), float(est.offset)]
            for s in (held if side == "R" else []) + conf:
                p, y, g, tri = tracked(s, side, False, True)
                r = {side: LR.summarize(DV.circ(p, y), g)}
                if side == "R" and s in conf:
                    # per-subject offset (batch 21 Amendment 2 item 5), sign kept
                    ft = {"phR": y, "tri": tri}
                    dm = np.isin(g, D.DECISION)
                    sp10 = LR.first10_split(ft, dm)
                    if sp10 is not None:
                        cal, ev = sp10
                        from sit_fuse_rtrbm.temporal.phase_estimator import calibrate as cb, apply_calibration as ap
                        raw_p = np.mod(est.sign * (p - est.offset), 2 * np.pi)   # undo the global map (sign is +-1)
                        _, d2 = cb(raw_p[cal], y[cal], signs=(est.sign,))
                        r["R_subjoff"] = LR.summarize(DV.circ(ap(raw_p[ev], est.sign, d2), y[ev]), g[ev])
                res["est"].setdefault(lab, {}).setdefault(s, {}).update(r)
            if side == "R":
                diffs = [abs(res["est"][lab][s]["R"][g][0] - dev["est"][cfg][s]["R"][g][0])
                         for s in held for g in res["est"][lab][s]["R"] if res["est"][lab][s]["R"][g][0] is not None]
                res["dev_check"][lab] = float(max(diffs))
                cal_dev = dev["est"][cfg]["_cal"]
                res["dev_check"][lab + "_cal"] = [out["R"], cal_dev]
        res["est"][lab]["_cal"] = out
    DV._FC.clear()
    json.dump(res, open(f_out + ".tmp", "w"), indent=1); os.replace(f_out + ".tmp", f_out)
    print("seed", seed, "done", round(time.time() - t0), "s; dev_check", {k: v for k, v in res["dev_check"].items() if not k.endswith("_cal")}, flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        run(int(a))
