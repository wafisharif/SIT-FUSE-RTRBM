"""Subject-level sufficient statistics for the H2(S), H9(P) and H24 replications (new subjects AB15-AB30).
usage: python cm_rep_subj.py <stage: h2|h9|h24> <budget_s>  -> rep_subj_<stage>.json (per seed)"""
import json, os, sys, time
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_analyze as A
import cm_h21 as H
import cm_h24 as H24
import cm_rep as P
import cm_rep_data as D
import cm_rep_run as RR
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge

REP = RR.REP
H2PAIRS = {"speed": ("w0", "pca_win"), "incline": ("canon", "gru_ae"), "height": ("w0", "gru_ae")}
H9M = RR.H9M
TS = RR.TS


def new_steady(F, inp):
    dfn, Wn = D.new_windows(inp, F.sc)
    sel = dfn.steady.values
    return dfn[sel].reset_index(drop=True), Wn[sel]


def stage_h2(seed):
    F = P.Frozen("S", "all", seed)
    df_o = F.sp["df"]
    tr_o = df_o.subj_i.isin(F.sp["tr_subj"]).values
    dfn, _ = new_steady(F, "S")
    sj = dfn.subj_i.values
    ids = [int(x) for x in np.unique(sj)]
    out = {"ids": ids}
    for tgt, models in H2PAIRS.items():
        mode = {"speed": 0, "incline": 2, "height": 3}[tgt]
        for m in models:
            E_o = np.load(F._path(m, "emb.npy")).astype(np.float32)
            E_n = np.load(f"{REP}/S_s{seed}_emb_{m}.npy").astype(np.float32)
            if tgt == "speed":
                oko = (df_o["mode"].values == 0) & df_o.steady.values
                okn = (dfn["mode"].values == 0)
                yo, yn = df_o.tspeed.values.astype(float), dfn.tspeed.values.astype(float)
                a, b = A.Zs(E_o[tr_o & oko], E_n[okn])
                pred = Ridge(alpha=10.0).fit(a, yo[tr_o & oko]).predict(b)
                y, s = yn[okn], sj[okn]
                out[f"{tgt}|{m}"] = [[int((s == i).sum()), float(y[s == i].sum()), float((y[s == i] ** 2).sum()),
                                      float(((pred[s == i] - y[s == i]) ** 2).sum())] for i in ids]
            else:
                k = "incline" if tgt == "incline" else "height"
                rho = {i: [] for i in ids}
                for d in (1, 0):
                    oko = (df_o["mode"].values == mode) & df_o.steady.values & (df_o.direction.values == d)
                    okn = (dfn["mode"].values == mode) & (dfn.direction.values == d)
                    a, b = A.Zs(E_o[tr_o & oko], E_n[okn])
                    p2 = Ridge(alpha=10.0).fit(a, df_o[k].values.astype(float)[tr_o & oko]).predict(b)
                    yy, s = dfn[k].values.astype(float)[okn], sj[okn]
                    for i in ids:
                        mm = s == i
                        rho[i].append(float(stats.spearmanr(p2[mm], yy[mm])[0]) if mm.sum() > 10 and np.ptp(yy[mm]) > 0 else np.nan)
                out[f"{tgt}|{m}"] = [float(np.nanmean(rho[i])) if not all(np.isnan(rho[i])) else np.nan for i in ids]
    return out


def stage_h9(seed):
    F = P.Frozen("P", "all", seed)
    df_o = F.sp["df"]
    tr_o = df_o.subj_i.isin(F.sp["tr_subj"]).values & df_o.steady.values
    dfn, _ = new_steady(F, "P")
    sj, yte = dfn.subj_i.values, dfn["mode"].values
    ids = [int(x) for x in np.unique(sj)]
    ytr = df_o["mode"].values[tr_o]
    out = {"ids": ids}
    for m in H9M:
        Etr = np.load(F._path(m, "emb.npy")).astype(np.float32)[tr_o]
        Ete = np.load(f"{REP}/P_s{seed}_emb_{m}.npy").astype(np.float32)
        C = np.zeros((len(ids), 4, 4))
        for r in range(5):
            rng = np.random.RandomState(10000 * seed + 100 * 5 + r)
            sel = np.concatenate([rng.choice(np.where(ytr == c)[0], max(2, int(round(0.05 * (ytr == c).sum()))), replace=False) for c in np.unique(ytr)])
            a, b = A.Zs(Etr[sel], Ete)
            rf = RandomForestClassifier(40, random_state=0, n_jobs=2, class_weight="balanced").fit(a, ytr[sel])
            p = rf.predict(b)
            for i, sid in enumerate(ids):
                mm = sj == sid
                np.add.at(C[i], (yte[mm].astype(int), p[mm].astype(int)), 1)
        out[m] = (C / 5).tolist()
    return out


def stage_h24(seed):
    F = P.Frozen("P", "all", seed)
    df_o = F.sp["df"]
    ph_o, ok_o = H.phase_table(df_o)
    dfn, Wn = D.new_windows("P", F.sc)
    ph_n, ok_n = H.phase_table(dfn)
    st_o = df_o.steady.values & ~df_o.trans.values & ok_o
    st_n = dfn.steady.values & ~dfn.trans.values & ok_n
    tr = np.where(st_o & df_o.subj_i.isin(F.sp["tr_subj"]).values)[0][::2]
    te = np.where(st_n)[0]
    sj = dfn.subj_i.values[te]
    ids = [int(x) for x in np.unique(sj)]
    out = {"ids": ids, "sse": {}, "n": [int((sj == i).sum()) for i in ids], "sy": [], "syy": []}
    from sklearn.preprocessing import StandardScaler
    Ys = []
    for t in TS:
        pt = H24.frame_phase(dfn, st_n, t)[te]
        Ys.append(np.stack([np.sin(2 * np.pi * pt / 100), np.cos(2 * np.pi * pt / 100)], 1))
    out["sy"] = [[[float(Y[sj == i, j].sum()) for j in range(2)] for i in ids] for Y in Ys]
    out["syy"] = [[[float((Y[sj == i, j] ** 2).sum()) for j in range(2)] for i in ids] for Y in Ys]
    for name in ("canon_wp1", "w0"):
        Htr = F.hidden_seq(name, F.Z[tr], TS)
        Hte = F.hidden_seq(name, Wn[te], TS)
        res = []
        for ti, t in enumerate(TS):
            po = H24.frame_phase(df_o, st_o, t)[tr]
            ytr = np.stack([np.sin(2 * np.pi * po / 100), np.cos(2 * np.pi * po / 100)], 1)
            sc = StandardScaler().fit(Htr[:, ti])
            pred = Ridge(alpha=1.0).fit(sc.transform(Htr[:, ti]), ytr).predict(sc.transform(Hte[:, ti]))
            res.append([[float(((pred[sj == i, j] - Ys[ti][sj == i, j]) ** 2).sum()) for j in range(2)] for i in ids])
        out["sse"][name] = res
    return out


if __name__ == "__main__":
    stage, budget = sys.argv[1], float(sys.argv[2])
    f = f"{P.HERE}/rep_subj_{stage}.json"
    res = json.load(open(f)) if os.path.exists(f) else {}
    t0 = time.time()
    for seed in range(1, 11):
        if str(seed) in res:
            continue
        if time.time() - t0 > budget:
            break
        res[str(seed)] = {"h2": stage_h2, "h9": stage_h9, "h24": stage_h24}[stage](seed)
        json.dump(res, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
        print(stage, "seed", seed, round(time.time() - t0), "s", flush=True)
