"""Descriptive (not pre-registered) breakdown of treadmill errors by task type from events.cutPoints / tasks:
steady speed (s*), acceleration/deceleration from or to rest (a* / d*), and frames between tasks (speed changes).
Uses the frozen per-fold models and calibrations of gg/eval_f*.json. -> gg/diag_tread.json"""
import json
import os
import sys

import h5py
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
import gg_run as GR
import cm_lf_est as E
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator


def main():
    f = h5py.File(G.MAT, "r")
    deref = lambda x: "".join(map(chr, f[x][()].ravel()))
    out = {}
    for fold in range(1, 6):
        ev = json.load(open(f"{GR.OUT}/eval_f{fold}.json"))
        trs, tes = GR.fold_subjects(fold); sc, _ = GR.scaler(fold)
        m = torch.load(f"{GR.OUT}/models/canon_wp1_f{fold}/m.pt", weights_only=False).eval()
        TR = {s: G.subject(s) for s in trs + tes}
        F = {s: GR.feats("RT", TR[s], sc, m) for s in trs + tes}
        Xs = np.concatenate([F[s][i][G.scored(t, "R", G.DECISION)] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        Xp = np.concatenate([F[s][i][G.scored(t, "R", G.DECISION) - 1] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0)).fit(Xs, Xp)
        est.sign, est.offset = ev["est"]["X"]["_cal"]
        allP = np.concatenate([t["P"] for s in trs for t in TR[s]]).astype(np.float64); mu, sd = allP.mean(0), allP.std(0)
        sgA, dlA = ev["est"]["AO-hip"]["_cal"]
        for s in tes:
            acc = {k: {"X": [], "AO-hip": []} for k in ("steady", "accel", "between")}
            for i, t in enumerate(TR[s]):
                if t["mode"] != "Tread":
                    continue
                e = f["Streaming"][s]["Tread"][t["incl"]]["events"]; cp = e["cutPoints"][()]
                tasks = [deref(r) for r in e["tasks"][()].ravel()]
                idx = G.scored(t, "R", G.DECISION); tt = idx / 60.0
                pX = est.phase_trial(F[s][i].astype(np.float64))[idx]
                pA = E.apply_cal(E.ao((t["P"][:, G.HIP_R] - mu[G.HIP_R]) / sd[G.HIP_R], 4.0, 2.0)[0][idx], sgA, dlA)
                eX, eA = E.circ_err_pct(pX, t["phR"][idx]), E.circ_err_pct(pA, t["phR"][idx])
                lab = np.full(len(idx), "between", dtype=object)
                for k, name in enumerate(tasks):
                    mk = (tt >= (cp[0, k] - 1) / 100) & (tt < (cp[1, k] - 1) / 100)
                    lab[mk] = "steady" if name.startswith("s") else "accel"
                for k in acc:
                    acc[k]["X"].append(eX[lab == k]); acc[k]["AO-hip"].append(eA[lab == k])
            out[s] = {k: {e_: [float(np.concatenate(v).mean()), int(len(np.concatenate(v)))] for e_, v in d.items()} for k, d in acc.items()}
    json.dump(out, open(f"{GR.OUT}/diag_tread.json", "w"), indent=1)
    for k in ("steady", "accel", "between"):
        x = np.mean([out[s][k]["X"][0] for s in G.SUBJ]); a = np.mean([out[s][k]["AO-hip"][0] for s in G.SUBJ])
        print(f"{k:8s} X {x:6.2f}  AO-hip {a:6.2f}  (X better in {sum(out[s][k]['X'][0] < out[s][k]['AO-hip'][0] for s in G.SUBJ)}/10)")


if __name__ == "__main__":
    main()
