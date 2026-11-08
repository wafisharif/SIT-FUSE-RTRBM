"""Batch 12 evaluation (PREREGISTRATION_12): phase gain canon_wp1 - w0 in each input condition.
usage: python cm_vel_eval.py <budget_s>   -> vel_eval/<cond>_s<seed>.json   (cond in P, V7, V14, V14s)"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_h21 as H
import cm_h24 as H24
import cm_rep as P
import cm_rep_data as D
import cm_vel as V
import cm_run as R
from sklearn.ensemble import RandomForestClassifier

TS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29]
OUT = f"{P.HERE}/vel_eval"
MODELS = ["canon_wp1", "w0"]


def new_win(F, cond):
    dfn, Wn = D.new_windows("P", F.sc)
    if cond != "P":
        idx, shuf = V.KINDS[cond]
        Wn = V.augment(Wn, F.sp["vel_stats"], shuf, 778) if False else _aug_new(Wn, F.sp["vel_stats"], shuf)
    return dfn, Wn


def _aug_new(Wn, st, shuf):
    return V.augment(Wn, st, shuf, 778)


def evaluate(F, df_o, dfT, WT):
    ph_o, ok_o = H.phase_table(df_o)
    ph_t, ok_t = H.phase_table(dfT)
    st_o = df_o.steady.values & ~df_o.trans.values & ok_o
    st_t = dfT.steady.values & ~dfT.trans.values & ok_t
    tr = np.where(st_o & df_o.subj_i.isin(F.sp["tr_subj"]).values)[0][::2]
    te = np.where(st_t)[0]
    res = {"n_train": int(len(tr)), "n_test": int(len(te)), "r2": {}}
    ang = lambda p: 2 * np.pi * p / 100.0
    for name in MODELS:
        Htr = F.hidden_seq(name, F.Z[tr], TS)
        Hte = F.hidden_seq(name, WT[te], TS)
        r = []
        for ti, t in enumerate(TS):
            po, pt = H24.frame_phase(df_o, st_o, t), H24.frame_phase(dfT, st_t, t)
            ytr = np.stack([np.sin(ang(po[tr])), np.cos(ang(po[tr]))], 1)
            yte = np.stack([np.sin(ang(pt[te])), np.cos(ang(pt[te]))], 1)
            r.append(H24.r2_sc(Htr[:, ti], ytr, Hte[:, ti], yte))
        res["r2"][name] = r
    return res


def mode_rf(F, df_o, dfT, WT):
    import cm_rep_run as RR
    tr_o = df_o.subj_i.isin(F.sp["tr_subj"]).values
    sel = dfT.steady.values
    dfs, Ws = dfT[sel].reset_index(drop=True), WT[sel]
    out = {}
    for m in MODELS:
        E_o = np.load(F._path(m, "emb.npy")).astype(np.float32)
        d, E = RR.stack(df_o, E_o, dfs, F.embed(m, Ws))
        tr = np.r_[tr_o, np.zeros(len(dfs), bool)]
        te = np.r_[np.zeros(len(df_o), bool), np.ones(len(dfs), bool)]
        out[m] = RR.h1_with_pred(E, d, tr, te)[0]
    return out


def one(cond, seed):
    F = P.Frozen(cond, "all", seed)
    df_o = F.sp["df"]
    dfn, Wn = new_win(F, cond)
    te_o = df_o.subj_i.isin(F.sp["te_subj"]).values
    r = {"new": evaluate(F, df_o, dfn, Wn), "orig": evaluate(F, df_o, df_o[te_o].reset_index(drop=True), F.Z[te_o])}
    r["new_mode"] = mode_rf(F, df_o, dfn, Wn)
    dn = json.load(open(f"{F.dir}/canon_wp1_s{seed}/done.json")) if cond != "P" else {}
    dw = json.load(open(f"{F.dir}/w0_s{seed}/done.json")) if cond != "P" else {}
    r["train"] = {"canon_wp1": dn, "w0": dw}
    return r


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t0, budget = time.time(), float(sys.argv[1])
    conds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["P", "V14", "V14s", "V7"]
    for cond in conds:
        for seed in range(1, 11):
            f = f"{OUT}/{cond}_s{seed}.json"
            if os.path.exists(f):
                continue
            if cond != "P" and not all(os.path.exists(f"{R.ROOT}/{cond}_all/{m}_s{seed}/done.json") for m in MODELS):
                continue
            if time.time() - t0 > budget:
                print("budget"); sys.exit(0)
            r = one(cond, seed)
            json.dump(r, open(f, "w"))
            print(cond, "seed", seed, round(time.time() - t0), "s", flush=True)
