"""Batch 15 (PREREGISTRATION_15): recurrence gain by subject and seed, with wrapped phase error.
usage: python3 cm_table15.py budget_s  -> table15/s{seed}.json (resumable); cm_table15_report.py summarises."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_h21 as H
import cm_rep as P
import cm_rep_data as D
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

OUT = f"{P.HERE}/table15"
MODELS = ("canon_wp1", "w0")


def targets(ph):
    a = 2 * np.pi * ph / 100.0
    return np.stack([np.sin(a), np.cos(a)], 1), a


def wrapped_deg(pred, ang):
    a = np.arctan2(pred[:, 0], pred[:, 1])
    return np.degrees(np.abs(np.angle(np.exp(1j * (a - ang)))))


def r2_within(pred, Y):
    pred, Y = pred.astype(np.float64), Y.astype(np.float64)  # float32 column sums are only good to ~2e-6 (see PREREG 15 note)
    sse = ((pred - Y) ** 2).sum(0)
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    return float(np.mean(1 - sse / sst)), [float(x) for x in sse], [float(x) for x in sst]


def fit_predict(Xtr, Ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    return Ridge(alpha=1.0).fit(sc.transform(Xtr), Ytr).predict(sc.transform(Xte))


def cohort_rows(subjects, pred, Y, ang):
    rows = {}
    for s in sorted(set(subjects)):
        m = subjects == s
        r2, sse, sst = r2_within(pred[m], Y[m])
        w = wrapped_deg(pred[m], ang[m])
        rows[str(s)] = dict(n=int(m.sum()), r2=r2, sse=sse, sst=sst, mae_deg=float(w.mean()), med_deg=float(np.median(w)),
                        rmse_deg=float(np.sqrt((w.astype(np.float64) ** 2).mean())))
    return rows


def one(seed):
    F = P.Frozen("P", "all", seed)
    df_o, Z = F.sp["df"], F.Z
    ph_o, ok_o = H.phase_table(df_o)
    dfn, Wn = D.new_windows("P", F.sc)
    ph_n, ok_n = H.phase_table(dfn)
    steady_o = df_o.steady.values & ~df_o.trans.values & ok_o
    steady_n = dfn.steady.values & ~dfn.trans.values & ok_n
    tr = np.where(steady_o & df_o.subj_i.isin(F.sp["tr_subj"]).values)[0][::2]
    te_o = np.where(steady_o & df_o.subj_i.isin(F.sp["te_subj"]).values)[0]
    te_n = np.where(steady_n)[0]
    Ytr, _ = targets(ph_o[tr])
    Yo, ao = targets(ph_o[te_o])
    Yn, an = targets(ph_n[te_n])
    out = {"v": 3, "seed": seed, "n_train": int(len(tr)), "orig": {}, "new": {}, "orig_pooled": {}, "new_pooled": {}}
    names_o = df_o.subject.values[te_o]
    names_n = dfn.subject.values[te_n]
    for m in MODELS:
        Xtr = F.hidden_seq(m, Z[tr], [29])[:, 0]
        po = fit_predict(Xtr, Ytr, F.hidden_seq(m, Z[te_o], [29])[:, 0])
        pn = fit_predict(Xtr, Ytr, F.hidden_seq(m, Wn[te_n], [29])[:, 0])
        out["orig"][m] = cohort_rows(names_o, po, Yo, ao)
        out["new"][m] = cohort_rows(names_n, pn, Yn, an)
        from sklearn.metrics import r2_score
        out["orig_pooled"][m] = dict(r2=float(np.mean([r2_score(Yo[:, j], po[:, j]) for j in range(2)])), mae_deg=float(wrapped_deg(po, ao).mean()), rmse_deg=float(np.sqrt((wrapped_deg(po, ao).astype(np.float64) ** 2).mean())))
        out["new_pooled"][m] = dict(r2=float(np.mean([r2_score(Yn[:, j], pn[:, j]) for j in range(2)])), mae_deg=float(wrapped_deg(pn, an).mean()), rmse_deg=float(np.sqrt((wrapped_deg(pn, an).astype(np.float64) ** 2).mean())))
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t0, budget = time.time(), float(sys.argv[1])
    for seed in range(1, 11):
        f = f"{OUT}/s{seed}.json"
        if os.path.exists(f) and json.load(open(f)).get("v") == 3:
            continue
        if time.time() - t0 > budget:
            print("budget")
            break
        json.dump(one(seed), open(f, "w"))
        print("seed", seed, round(time.time() - t0), "s", flush=True)
