import json
import logging
import os
import sys
import warnings

import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from scipy.stats import rankdata

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
HERE = f"{REPO}/experiments/camargo"
sys.path.insert(0, HERE)
import cm_split as S

ROOT = f"{HERE}/runs"
RBMS = ["canon", "canon_wp1", "w0"]
BASES = ["statfeat", "pca_frame", "pca_win", "mlp_ae", "gru_ae"]
LEARNED_BASES = ["pca_frame", "pca_win", "mlp_ae", "gru_ae"]


def emb(inp, train, model, seed):
    p = f"{ROOT}/{inp}_{train}/{model}_s{seed}/emb.npy"
    return np.load(p).astype(np.float32) if os.path.exists(f"{ROOT}/{inp}_{train}/{model}_s{seed}/done.json") else None


def split_info(seed, inp):
    sp = S.get_split(seed, inp)
    df = sp["df"]
    tr = df.subj_i.isin(sp["tr_subj"]).values
    te = df.subj_i.isin(sp["te_subj"]).values
    return df, tr, te


def Zs(a_tr, a_te):
    mu, sd = a_tr.mean(0), a_tr.std(0) + 1e-8
    return (a_tr - mu) / sd, (a_te - mu) / sd


def h1_probe(E, df, tr, te):
    m_tr = tr & df.steady.values
    m_te = te & df.steady.values
    ytr, yte = df["mode"].values[m_tr], df["mode"].values[m_te]
    A, B = Zs(E[m_tr], E[m_te])
    lin = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(A, ytr)
    rf = RandomForestClassifier(40, random_state=0, n_jobs=2, class_weight="balanced").fit(A[::4], ytr[::4])
    return {"lin": balanced_accuracy_score(yte, lin.predict(B)), "rf": balanced_accuracy_score(yte, rf.predict(B))}


def signed(df, mode):
    k = "incline" if mode == 2 else "height"
    d = df.direction.values
    return np.where(d == 1, df[k].values, -df[k].values).astype(float)


def h2_probe(E, df, tr, te):
    out = {}
    for name, mode in (("speed", 0), ("incline", 2), ("height", 3)):
        base = df["mode"].values == mode
        if mode == 0:
            y = df.tspeed.values
            ok = base & df.steady.values
        else:
            y = signed(df, mode)
            ok = base & df.steady.values & (df.direction.values >= 0)
        m_tr, m_te = tr & ok, te & ok
        A, B = Zs(E[m_tr], E[m_te])
        pred = Ridge(alpha=10.0).fit(A, y[m_tr]).predict(B)
        out[name + "_rho"] = float(stats.spearmanr(pred, y[m_te])[0])
        if mode == 0:
            out["speed_r2"] = float(r2_score(y[m_te], pred))
        else:
            k = "incline" if mode == 2 else "height"
            rr = []
            for d in (1, 0):
                okd = base & df.steady.values & (df.direction.values == d)
                a_tr, a_te = tr & okd, te & okd
                A2, B2 = Zs(E[a_tr], E[a_te])
                yy = df[k].values.astype(float)
                p2 = Ridge(alpha=10.0).fit(A2, yy[a_tr]).predict(B2)
                rr.append(float(stats.spearmanr(p2, yy[a_te])[0]))
            out[name + "_rho_within"] = float(np.mean(rr))
    return out


def h4_probe(E, df, tr, te):
    ok = (df["mode"].values >= 2) & (df.steady.values | df.trans.values)
    m_tr, m_te = tr & ok, te & ok
    ytr, yte = df.trans.values[m_tr].astype(int), df.trans.values[m_te].astype(int)
    A, B = Zs(E[m_tr], E[m_te])
    lin = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(A, ytr)
    rf = RandomForestClassifier(40, random_state=0, n_jobs=2, class_weight="balanced").fit(A[::4], ytr[::4])
    return {"t_lin": balanced_accuracy_score(yte, lin.predict(B)), "t_rf": balanced_accuracy_score(yte, rf.predict(B))}


def auroc(neg, pos):
    s = np.concatenate([neg, pos])
    r = rankdata(s)
    n1, n2 = len(neg), len(pos)
    return float((r[n1:].sum() - n2 * (n2 + 1) / 2) / (n1 * n2))


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def contrast(a, b, seeds_ok=None):
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    if n < 2 or d.std(ddof=1) == 0:
        return float(d.mean()), float("nan"), float("nan"), 1.0
    t, p = stats.ttest_1samp(d, 0.0)
    rng = np.random.default_rng(0)
    bs = np.sort([rng.choice(d, n).mean() for _ in range(4000)])
    return float(d.mean()), float(bs[100]), float(bs[3899]), float(p)
