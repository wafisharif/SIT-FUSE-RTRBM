"""Subject-level robustness for the H21 replication (canon_wp1 vs w0 last-step hidden, phase sin/cos, new subjects)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_rep as P, cm_rep_data as D, cm_h21 as H
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

OUT = "rep_h21subj.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
t0 = time.time()
for seed in range(1, 11):
    if str(seed) in res:
        continue
    if time.time() - t0 > 60:
        break
    F = P.Frozen("P", "all", seed)
    df_o = F.sp["df"]; ph_o, ok_o = H.phase_table(df_o)
    dfn, Wn = D.new_windows("P", F.sc); ph_n, ok_n = H.phase_table(dfn)
    st_o = df_o.steady.values & ~df_o.trans.values & ok_o
    st_n = dfn.steady.values & ~dfn.trans.values & ok_n
    tr = np.where(st_o & df_o.subj_i.isin(F.sp["tr_subj"]).values)[0][::2]
    te = np.where(st_n)[0]
    ang = lambda p: 2 * np.pi * p / 100.0
    Ytr = np.stack([np.sin(ang(ph_o[tr])), np.cos(ang(ph_o[tr]))], 1)
    Yte = np.stack([np.sin(ang(ph_n[te])), np.cos(ang(ph_n[te]))], 1)
    sj = dfn.subj_i.values[te]
    out = {"ids": [int(x) for x in np.unique(sj)], "sse": {}}
    for name in ("canon_wp1", "w0"):
        Xtr = F.hidden_seq(name, F.Z[tr], [29])[:, 0]
        Xte = F.hidden_seq(name, Wn[te], [29])[:, 0]
        sc = StandardScaler().fit(Xtr)
        pred = Ridge(alpha=1.0).fit(sc.transform(Xtr), Ytr).predict(sc.transform(Xte))
        out["sse"][name] = [float(((pred[sj == i] - Yte[sj == i]) ** 2).sum()) for i in out["ids"]]
    out["n"] = [int((sj == i).sum()) for i in out["ids"]]
    out["sst"] = [float(((Yte[sj == i] - Yte.mean(0)) ** 2).sum()) for i in out["ids"]]
    res[str(seed)] = out
    json.dump(res, open(OUT, "w"))
    print("seed", seed, round(time.time() - t0), "s", flush=True)
