"""PREREGISTRATION_10: per-subject standardisation (H12') and complementarity (H11') on AB15-AB30, frozen models.
usage: python cm_rep_sn.py <budget_s>   -> rep_sn.json (resumable per split)"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_analyze as A
import cm_rep as P
import cm_rep_data as D
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

OUT = "rep_sn.json"
MODELS = ["canon", "statfeat", "pca_frame", "pca_win", "mlp_ae", "gru_ae"]


def probe(Etr, ytr, Ete, yte):
    a, b = A.Zs(Etr, Ete)
    lin = LogisticRegression(max_iter=3000, class_weight="balanced").fit(a, ytr)
    rf = RandomForestClassifier(40, random_state=0, n_jobs=2, class_weight="balanced").fit(a[::4], ytr[::4])
    return {"lin": balanced_accuracy_score(yte, lin.predict(b)), "rf": balanced_accuracy_score(yte, rf.predict(b))}


def subjnorm(E, subj):
    out = np.empty_like(E)
    for s in np.unique(subj):
        m = subj == s
        out[m] = (E[m] - E[m].mean(0)) / (E[m].std(0) + 1e-6)
    return out


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
t0 = time.time(); budget = float(sys.argv[1])
for seed in range(1, 11):
    if str(seed) in res:
        continue
    if time.time() - t0 > budget:
        break
    F = P.Frozen("P", "all", seed)
    df_o = F.sp["df"]
    tr_o = df_o.subj_i.isin(F.sp["tr_subj"]).values
    dfn, Wn = D.new_windows("P", F.sc)
    st_o, st_n = df_o.steady.values, dfn.steady.values
    mtr = tr_o & st_o
    ytr, yte = df_o["mode"].values[mtr], dfn["mode"].values[st_n]
    r, raw_o, raw_n = {}, {}, {}
    for m in MODELS:
        raw_o[m] = np.load(F._path(m, "emb.npy")).astype(np.float32)
        raw_n[m] = F.embed(m, Wn)
        sn_o = subjnorm(raw_o[m], df_o.subj_i.values)
        sn_n = subjnorm(raw_n[m], dfn.subj_i.values)
        r["raw_" + m] = probe(raw_o[m][mtr], ytr, raw_n[m][st_n], yte)
        r["sn_" + m] = probe(sn_o[mtr], ytr, sn_n[st_n], yte)
    # H11' concat (each block standardised with the training windows' statistics, as in cm_e45)
    def std_with_train(E_o, E_n):
        mu, sd = E_o[tr_o].mean(0), E_o[tr_o].std(0) + 1e-8
        return (E_o - mu) / sd, (E_n - mu) / sd
    co, cn = std_with_train(raw_o["canon"], raw_n["canon"])
    so, sn_ = std_with_train(raw_o["statfeat"], raw_n["statfeat"])
    cat_o, cat_n = np.concatenate([co, so], 1), np.concatenate([cn, sn_], 1)
    r["concat"] = probe(cat_o[mtr], ytr, cat_n[st_n], yte)
    res[str(seed)] = r
    json.dump(res, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)
    print("seed", seed, round(time.time() - t0), "s", flush=True)
