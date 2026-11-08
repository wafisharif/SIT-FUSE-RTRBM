"""Batch 9 evaluation (PREREGISTRATION_9): per-split, frozen models; primary = 13 new subjects, secondary = original test subjects.
usage: python cm_pred_eval.py <budget_s>   -> pred_eval/s<seed>.json"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_analyze as A
import cm_h21 as H
import cm_h24 as H24
import cm_rep as P
import cm_rep_data as D
import cm_rep_run as RR
import cm_run as R

OUT = f"{P.HERE}/pred_eval"
RB = ["wp1_pred", "w0_pred", "canon_wp1", "w0"]
TS = RR.TS


def evaluate(F, df_o, dfT, WT, which):
    ph_o, ok_o = H.phase_table(df_o)
    ph_t, ok_t = H.phase_table(dfT)
    st_o = df_o.steady.values & ~df_o.trans.values & ok_o
    st_t = dfT.steady.values & ~dfT.trans.values & ok_t
    tr = np.where(st_o & df_o.subj_i.isin(F.sp["tr_subj"]).values)[0][::2]
    te = np.where(st_t)[0]
    res = {"n_train": int(len(tr)), "n_test": int(len(te)), "r2": {}, "pca_win_r2": None}
    ang = lambda p: 2 * np.pi * p / 100.0
    for name in RB:
        Htr = F.hidden_seq(name, F.Z[tr], TS)
        Hte = F.hidden_seq(name, WT[te], TS)
        r = []
        for ti, t in enumerate(TS):
            po, pt = H24.frame_phase(df_o, st_o, t), H24.frame_phase(dfT, st_t, t)
            ytr = np.stack([np.sin(ang(po[tr])), np.cos(ang(po[tr]))], 1)
            yte = np.stack([np.sin(ang(pt[te])), np.cos(ang(pt[te]))], 1)
            r.append(H24.r2_sc(Htr[:, ti], ytr, Hte[:, ti], yte))
        res["r2"][name] = r
    # window PCA, phase at the last frame (H21 protocol)
    ytr = np.stack([np.sin(ang(ph_o[tr])), np.cos(ang(ph_o[tr]))], 1)
    yte = np.stack([np.sin(ang(ph_t[te])), np.cos(ang(ph_t[te]))], 1)
    Etr, Ete = F.embed("pca_win", F.Z[tr]), F.embed("pca_win", WT[te])
    res["pca_win_r2"] = H24.r2_sc(Etr, ytr, Ete, yte)
    return res


def mode_acc(F, df_o, dfT, WT):
    tr_o = df_o.subj_i.isin(F.sp["tr_subj"]).values
    sel = dfT.steady.values
    dfs, Ws = dfT[sel].reset_index(drop=True), WT[sel]
    out = {"n": int(len(dfs))}
    for m in ("wp1_pred", "canon_wp1", "w0_pred"):
        E_o = np.load(F._path(m, "emb.npy")).astype(np.float32)
        E_n = F.embed(m, Ws)
        d, E = RR.stack(df_o, E_o, dfs, E_n)
        tr = np.r_[tr_o, np.zeros(len(dfs), bool)]
        te = np.r_[np.zeros(len(df_o), bool), np.ones(len(dfs), bool)]
        h1, *_ = RR.h1_with_pred(E, d, tr, te)
        out[m] = h1
    # one-step prediction error and free energy on the evaluation windows
    for m in ("wp1_pred", "w0_pred", "canon_wp1", "canon"):
        mm = F.rbm(m)
        sc = [R.rbm_scores(mm, Ws[s:s + 2048]) for s in range(0, len(Ws), 2048)]
        out[m + "_pe"] = float(np.concatenate([x["pe"] for x in sc]).mean())
        out[m + "_re"] = float(np.concatenate([x["re"] for x in sc]).mean())
    return out


def one(seed):
    F = P.Frozen("P", "all", seed)
    df_o = F.sp["df"]
    dfn, Wn = D.new_windows("P", F.sc)
    r = {"new": evaluate(F, df_o, dfn, Wn, "new"), "new_mode": mode_acc(F, df_o, dfn, Wn)}
    te_o = df_o.subj_i.isin(F.sp["te_subj"]).values
    dfo, Wo = df_o[te_o].reset_index(drop=True), F.Z[te_o]
    r["orig"] = evaluate(F, df_o, dfo, Wo, "orig")
    r["orig_mode"] = mode_acc(F, df_o, dfo, Wo)
    return r


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time(); budget = float(sys.argv[1])
    for seed in range(1, 11):
        f = f"{OUT}/s{seed}.json"
        if os.path.exists(f):
            continue
        if time.time() - t0 > budget:
            print("budget"); break
        r = one(seed)
        json.dump(r, open(f, "w"))
        print("seed", seed, round(time.time() - t0), "s", flush=True)
