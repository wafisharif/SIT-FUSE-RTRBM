"""Frozen-model replication on AB15-AB30 (PREREGISTRATION_7_phase.md, Addendum D).
usage: python cm_rep_run.py <INP> <seed> <stage> [budget_s]    stages: core | h3 | phase | sanity
Results in rep/<INP>_s<seed>_<stage>.json (+ per-window predictions / scores in .npz)."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_analyze as A
import cm_h21 as H
import cm_rep as P
import cm_rep_data as D
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

REP = f"{P.HERE}/rep"
MODELS = P.ALL_MODELS
H9M = ["canon", "pca_frame", "pca_win", "mlp_ae", "gru_ae"]
TS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29]


def out(inp, seed, stage):
    return f"{REP}/{inp}_s{seed}_{stage}"


def stack(df_o, E_o, df_n, E_n):
    cols = ["subject", "trial", "k", "mode", "incline", "height", "lspeed", "direction", "tspeed", "static", "steady", "trans", "subj_i"]
    d = pd.concat([df_o[cols], df_n[cols]], ignore_index=True)
    return d, np.concatenate([E_o, E_n]).astype(np.float32)


def h1_with_pred(E, df, tr, te):
    """identical to cm_analyze.h1_probe but also returns the predictions (for subject-level bootstrap)."""
    m_tr = tr & df.steady.values
    m_te = te & df.steady.values
    ytr, yte = df["mode"].values[m_tr], df["mode"].values[m_te]
    a, b = A.Zs(E[m_tr], E[m_te])
    lin = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(a, ytr)
    rf = RandomForestClassifier(40, random_state=0, n_jobs=2, class_weight="balanced").fit(a[::4], ytr[::4])
    pl, pr = lin.predict(b), rf.predict(b)
    return {"lin": balanced_accuracy_score(yte, pl), "rf": balanced_accuracy_score(yte, pr)}, pl.astype(np.int8), pr.astype(np.int8), np.where(m_te)[0]


def h9_probe(Etr, ytr, Ete, yte, seed, f=0.05):
    rf_a = []
    for r in range(5):
        rng = np.random.RandomState(10000 * seed + 100 * int(f * 100) + r)
        sel = []
        for c in np.unique(ytr):
            ic = np.where(ytr == c)[0]
            sel.append(rng.choice(ic, max(2, int(round(f * len(ic)))), replace=False))
        sel = np.concatenate(sel)
        a, b = A.Zs(Etr[sel], Ete)
        rf = RandomForestClassifier(40, random_state=0, n_jobs=2, class_weight="balanced").fit(a, ytr[sel])
        rf_a.append(balanced_accuracy_score(yte, rf.predict(b)))
    return float(np.mean(rf_a))


def stage_core(inp, seed, sanity=False):
    F = P.Frozen(inp, "all", seed)
    df_o = F.sp["df"]
    tr_o = df_o.subj_i.isin(F.sp["tr_subj"]).values
    if sanity:  # treat the split's own test subjects as the "new" set
        te_o = df_o.subj_i.isin(F.sp["te_subj"]).values
        dfn, Wn = df_o[te_o].reset_index(drop=True), F.Z[te_o]
    else:
        dfn, Wn = D.new_windows(inp, F.sc)
    sel = dfn.steady.values  # all probes below use steady windows of the test subjects
    dfn_s, Wn_s = dfn[sel].reset_index(drop=True), Wn[sel]
    res = {"n_new": int(len(dfn_s)), "h1": {}, "h2": {}, "h9": {}}
    preds = {}
    for m in MODELS:
        E_o = np.load(F._path(m, "emb.npy")).astype(np.float32)
        E_n = F.embed(m, Wn_s)
        df_all, E_all = stack(df_o, E_o, dfn_s, E_n)
        tr = np.r_[tr_o, np.zeros(len(dfn_s), bool)]
        te = np.r_[np.zeros(len(df_o), bool), np.ones(len(dfn_s), bool)]
        h1, pl, pr, idx = h1_with_pred(E_all, df_all, tr, te)
        res["h1"][m] = h1
        preds[f"{m}_lin"], preds[f"{m}_rf"] = pl, pr
        res["h2"][m] = A.h2_probe(E_all, df_all, tr, te)
        if inp == "P" and m in H9M:
            mtr = tr & df_all.steady.values
            res["h9"][m] = h9_probe(E_all[mtr], df_all["mode"].values[mtr], E_n, dfn_s["mode"].values, seed)
        if not sanity:
            np.save(f"{out(inp, seed, 'emb')}_{m}.npy", E_n.astype(np.float16))
    ys = dfn_s["mode"].values.astype(np.int8)
    np.savez(out(inp, seed, "core") + ".npz", y=ys, subj=dfn_s.subj_i.values.astype(np.int16), **preds)
    return res


def stage_h3(inp, seed, sanity=False):
    F = P.Frozen(inp, "lt", seed)
    df_o = F.sp["df"]
    if sanity:
        te_o = df_o.subj_i.isin(F.sp["te_subj"]).values
        dfn, Wn = df_o[te_o].reset_index(drop=True), F.Z[te_o]
    else:
        dfn, Wn = D.new_windows(inp, F.sc)
    keep = dfn.steady.values & (dfn["mode"].values >= 1)  # levelground (negatives) + ramp/stair (positives)
    dfn_s, Wn_s = dfn[keep].reset_index(drop=True), Wn[keep]
    kinds = {"fe": "canon:fe", "pe": "canon:pe", "re": "canon:re", "pca_win": "pca_win", "mlp_ae": "mlp_ae", "gru_ae": "gru_ae",
             "ar5": "ctrl:ar5", "mahal_frame": "ctrl:mahal_frame", "mahal_diff": "ctrl:mahal_diff"}
    sc = {k: F.score(v, Wn_s) for k, v in kinds.items()}
    np.savez(out(inp, seed, "h3") + ".npz", mode=dfn_s["mode"].values.astype(np.int8), subj=dfn_s.subj_i.values.astype(np.int16), **sc)
    neg = dfn_s["mode"].values == 1
    pos = dfn_s["mode"].values >= 2
    return {"n_neg": int(neg.sum()), "n_pos": int(pos.sum()), "auroc": {k: A.auroc(v[neg], v[pos]) for k, v in sc.items()}}


def stage_phase(inp, seed):
    F = P.Frozen(inp, "all", seed)
    df_o = F.sp["df"]
    ph_o, ok_o = H.phase_table(df_o)
    dfn, Wn = D.new_windows(inp, F.sc)
    ph_n, ok_n = H.phase_table(dfn)
    st_o = df_o.steady.values & ~df_o.trans.values & ok_o
    st_n = dfn.steady.values & ~dfn.trans.values & ok_n
    tr = np.where(st_o & df_o.subj_i.isin(F.sp["tr_subj"]).values)[0][::2]
    te = np.where(st_n)[0]
    res = {"n_train": int(len(tr)), "n_test": int(len(te)), "r2": {}}
    Wte = Wn[te]

    def y_at(df, ph_fn, idx):
        a = 2 * np.pi * ph_fn(idx) / 100.0
        return np.stack([np.sin(a), np.cos(a)], 1)
    # last-frame phase (H21) and per-t phase (H24)
    for name in ("canon_wp1", "w0", "canon"):
        Htr = F.hidden_seq(name, F.Z[tr], TS)
        Hte = F.hidden_seq(name, Wte, TS)
        r = []
        for ti, t in enumerate(TS):
            pt_o = H_frame(df_o, st_o, t)
            pt_n = H_frame(dfn, st_n, t)
            ytr = np.stack([np.sin(2 * np.pi * pt_o[tr] / 100), np.cos(2 * np.pi * pt_o[tr] / 100)], 1)
            yte = np.stack([np.sin(2 * np.pi * pt_n[te] / 100), np.cos(2 * np.pi * pt_n[te] / 100)], 1)
            r.append(H_r2(Htr[:, ti], ytr, Hte[:, ti], yte))
        res["r2"][name] = r
    return res


def H_frame(df, ok_window, t):
    import cm_h24 as H24
    return H24.frame_phase(df, ok_window, t)


def H_r2(Xtr, Ytr, Xte, Yte):
    import cm_h24 as H24
    return H24.r2_sc(Xtr, Ytr, Xte, Yte)


if __name__ == "__main__":
    inp, seed, stage = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    os.makedirs(REP, exist_ok=True)
    f = out(inp, seed, stage) + ".json"
    if os.path.exists(f) and stage != "sanity":
        print("exists", f)
        sys.exit(0)
    t0 = time.time()
    if stage == "sanity":
        r = {"core": stage_core(inp, seed, True), "h3": stage_h3(inp, seed, True)}
        json.dump(r, open(f, "w"), indent=1)
    else:
        r = {"core": stage_core, "h3": stage_h3, "phase": stage_phase}[stage](inp, seed)
        json.dump(r, open(f + ".tmp", "w"))
        os.replace(f + ".tmp", f)
    print(inp, seed, stage, "done", round(time.time() - t0), "s")
