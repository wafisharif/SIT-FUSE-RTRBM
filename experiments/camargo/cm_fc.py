"""Batch 11 (PREREGISTRATION_11): phase forecasting with frozen models."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_h21 as H
import cm_h24 as H24
import cm_rep as P
import cm_rep_data as D

HOR = [0, 5, 10, 20, 40]
T = H.T


def phase_at(df, h):
    """phase (0-100) at frame (k+1)*T-1+h of each window and validity of the span window-start..forecast sample."""
    ph = np.full(len(df), np.nan, np.float32)
    ok = np.zeros(len(df), bool)
    cache = {}
    for i, (subj, trial, k) in enumerate(zip(df.subject.values, df.trial.values, df.k.values)):
        key = (subj, trial)
        if key not in cache:
            p = H.trial_phase(subj, trial)
            if len(p) == 0:
                cache[key] = None
            else:
                z0 = (p == 0).astype(np.int8)
                d = np.diff(np.r_[0, z0, 0])
                st, en = np.where(d == 1)[0], np.where(d == -1)[0]
                bad = np.zeros(len(p), np.int32)
                for a, b in zip(st, en):
                    if b - a > 3:
                        bad[a:b] = 1
                cache[key] = (p, np.r_[0, np.cumsum(bad)])
        c = cache[key]
        if c is None:
            continue
        p, cs = c
        a = int(round(k * T * 10 / 3))
        b = int(round(((k + 1) * T - 1 + h) * 10 / 3))
        if h == 0:
            b = min(b, len(p) - 1)
        elif b > len(p) - 1:
            continue
        if a > b:
            continue
        if cs[b + 1] - cs[a] == 0:
            ph[i] = p[b]
            ok[i] = True
    return ph, ok


def tgt(ph):
    a = 2 * np.pi * ph / 100.0
    return np.stack([np.sin(a), np.cos(a)], 1)


def check_h0(df):
    ph0, ok0 = H.phase_table(df)
    ph, ok = phase_at(df, 0)
    assert (ok0 == ok).all() and np.allclose(ph0[ok0], ph[ok]), "h=0 does not reproduce H21 targets"
    return True


def common(df):
    """steady, non-transition windows valid at every horizon; returns mask and phases per horizon."""
    base = df.steady.values & ~df.trans.values
    phs, m = {}, base.copy()
    for h in HOR:
        ph, ok = phase_at(df, h)
        phs[h] = ph
        m &= ok
    return m, phs


MODELS_RBM = ["canon_wp1", "w0", "canon"]
MODELS_BASE = ["pca_win", "mlp_ae", "gru_ae"]


def feats(F, name, W):
    if name in MODELS_RBM:
        return F.hidden_seq(name, W, [29])[:, 0]
    return F.embed(name, W)


def evaluate(F, df_o, dfT, WT):
    m_o, ph_o = common(df_o)
    m_t, ph_t = common(dfT)
    tr = np.where(m_o & df_o.subj_i.isin(F.sp["tr_subj"]).values)[0][::2]
    te = np.where(m_t)[0]
    res = {"n_train": int(len(tr)), "n_test": int(len(te)), "r2": {}, "oracle": []}
    Ytr = {h: tgt(ph_o[h][tr]) for h in HOR}
    Yte = {h: tgt(ph_t[h][te]) for h in HOR}
    for h in HOR:
        res["oracle"].append(H24.r2_sc(tgt(ph_o[0][tr]), Ytr[h], tgt(ph_t[0][te]), Yte[h]))
    for name in MODELS_RBM + MODELS_BASE:
        Xtr, Xte = feats(F, name, F.Z[tr]), feats(F, name, WT[te])
        res["r2"][name] = [H24.r2_sc(Xtr, Ytr[h], Xte, Yte[h]) for h in HOR]
    return res


def one(seed):
    F = P.Frozen("P", "all", seed)
    df_o = F.sp["df"]
    dfn, Wn = D.new_windows("P", F.sc)
    te_o = df_o.subj_i.isin(F.sp["te_subj"]).values
    return {"new": evaluate(F, df_o, dfn, Wn),
            "orig": evaluate(F, df_o, df_o[te_o].reset_index(drop=True), F.Z[te_o])}


if __name__ == "__main__":
    out = f"{P.HERE}/fc"
    os.makedirs(out, exist_ok=True)
    t0, budget = time.time(), float(sys.argv[1])
    if not os.path.exists(f"{out}/check.json"):
        sp = P.S.get_split(1, "P", None)
        check_h0(sp["df"])
        dfn, _ = D.new_windows("P", sp["sc"])
        check_h0(dfn)
        json.dump({"h0_reproduces_H21": True}, open(f"{out}/check.json", "w"))
        print("h=0 check passed")
    for seed in range(1, 11):
        f = f"{out}/s{seed}.json"
        if os.path.exists(f):
            continue
        if time.time() - t0 > budget:
            print("budget"); break
        json.dump(one(seed), open(f, "w"))
        print("seed", seed, round(time.time() - t0), "s", flush=True)
