"""PREREGISTRATION_16 parts A (hidden-state reset / history length) and B (transition windows). Frozen models.
usage: python3 cm_fu_ab.py budget_s -> fu_ab/s{seed}.json (resumable)"""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_h21 as H
import cm_rep as P
import cm_rep_data as D
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

OUT = f"{P.HERE}/fu_ab"
LS = [1, 2, 3, 5, 8, 12, 17, 23, 30]
MODELS = ("canon_wp1", "w0")
T = 30


def tgt(ph):
    a = 2 * np.pi * ph / 100.0
    return np.stack([np.sin(a), np.cos(a)], 1), a


def feat(m, W, L, n=2048):
    out = []
    with torch.no_grad():
        for s in range(0, len(W), n):
            out.append(m.forward(torch.as_tensor(W[s:s + n, T - L:, :]))[:, -1, :].numpy())
    return np.concatenate(out).astype(np.float32)


def metrics(pred, Y, ang):
    r2 = float(np.mean([r2_score(Y[:, j], pred[:, j]) for j in range(2)]))
    a = np.arctan2(pred[:, 0], pred[:, 1])
    w = np.degrees(np.abs(np.angle(np.exp(1j * (a - ang)))))
    return dict(r2=r2, mae_pct=float(w.mean() / 3.6), n=int(len(Y)))


class Ridger:
    def __init__(self, X, Y):
        self.sc = StandardScaler().fit(X)
        self.r = Ridge(alpha=1.0).fit(self.sc.transform(X), Y)

    def __call__(self, X):
        return self.r.predict(self.sc.transform(X))


def one(seed):
    F = P.Frozen("P", "all", seed)
    df_o, Z = F.sp["df"], F.Z
    ph_o, ok_o = H.phase_table(df_o)
    dfn, Wn = D.new_windows("P", F.sc)
    ph_n, ok_n = H.phase_table(dfn)
    st_o = df_o.steady.values & ~df_o.trans.values & ok_o
    st_n = dfn.steady.values & ~dfn.trans.values & ok_n
    tr = np.where(st_o & df_o.subj_i.isin(F.sp["tr_subj"]).values)[0][::2]
    te_o = np.where(st_o & df_o.subj_i.isin(F.sp["te_subj"]).values)[0]
    te_n = np.where(st_n)[0]
    # transition windows (all of them valid-phase in this data; ok is still applied)
    tt_o = np.where(df_o.trans.values & ok_o & df_o.subj_i.isin(F.sp["te_subj"]).values)[0]
    tt_n = np.where(dfn.trans.values & ok_n)[0]
    Ytr, _ = tgt(ph_o[tr])
    sets = {"orig": (Z[te_o],) + tgt(ph_o[te_o]), "new": (Wn[te_n],) + tgt(ph_n[te_n])}
    tsets = {"orig": (Z[tt_o],) + tgt(ph_o[tt_o]) + (df_o["mode"].values[tt_o],),
             "new": (Wn[tt_n],) + tgt(ph_n[tt_n]) + (dfn["mode"].values[tt_n],)}
    out = {"seed": seed, "A": {}, "B": {}, "w0_invariance": 0.0}
    for g in ("orig", "new"):
        out["A"][g] = {m: {"readA": {}, "readB": {}} for m in MODELS}
        out["B"][g] = {m: {} for m in MODELS}
    for m in MODELS:
        mdl = F.rbm(m)
        Xtr = {L: feat(mdl, Z[tr], L) for L in LS}
        rA = Ridger(Xtr[30], Ytr)
        rB = {L: Ridger(Xtr[L], Ytr) for L in LS}
        for g, (W, Y, ang) in sets.items():
            f30 = None
            for L in LS:
                X = feat(mdl, W, L)
                if L == 30:
                    f30 = X
                if m == "w0":
                    if L == 1:
                        ref = X
                    out["w0_invariance"] = max(out["w0_invariance"], float(np.abs(X - ref).max()))
                out["A"][g][m]["readA"][str(L)] = metrics(rA(X), Y, ang)
                out["A"][g][m]["readB"][str(L)] = metrics(rB[L](X), Y, ang)
            out["B"][g][m]["steady"] = metrics(rA(f30), Y, ang)
        for g, (W, Y, ang, md) in tsets.items():
            X = feat(mdl, W, 30)
            out["B"][g][m]["trans"] = metrics(rA(X), Y, ang)
            for k, nm in ((1, "level"), (2, "ramp"), (3, "stair")):
                s = md == k
                if s.sum() > 50:
                    out["B"][g][m]["trans_" + nm] = metrics(rA(X[s]), Y[s], ang[s])
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t0, budget = time.time(), float(sys.argv[1])
    for seed in range(1, 11):
        f = f"{OUT}/s{seed}.json"
        if os.path.exists(f):
            continue
        if time.time() - t0 > budget:
            print("budget"); break
        json.dump(one(seed), open(f, "w"))
        print("seed", seed, round(time.time() - t0), "s", flush=True)
