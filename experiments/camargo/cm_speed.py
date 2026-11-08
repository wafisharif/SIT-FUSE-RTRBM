"""PREREGISTRATION_16 part C: held-out treadmill speeds (>= 1.5 m/s removed from training, validation and scaler).
usage: python3 cm_speed.py train budget_s | python3 cm_speed.py eval budget_s"""
import json, multiprocessing as mp, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SEEDS = list(range(1, 11))
MODELS = ("canon_wp1", "w0")
CUT = 1.5
TAG = "_spd"


def speed_split(seed, inp="P", modes=None):
    """cm_split.get_split for input P with held-out-speed windows removed from the training and validation sets."""
    from sklearn.preprocessing import StandardScaler
    import cm_split as S
    assert inp == "P"
    df, IK, IMU, cols = S.global_data()
    X = IK
    tr_s, va_s, te_s = S.subject_split(seed)
    held = ((df["mode"].values == 0) & (df.tspeed.values >= CUT))
    dfm = df.copy()
    dfm["static"] = df["static"].values | held
    tr_idx = S.capped(dfm, tr_s, seed, modes)
    va_idx = S.capped(dfm, va_s, seed, modes)
    assert not held[tr_idx].any() and not held[va_idx].any()
    sc = StandardScaler().fit(X[tr_idx].reshape(-1, X.shape[2]))
    nonstatic = np.where(~df["static"].values & ~df["bad"].values)[0]
    Z = ((X[nonstatic] - sc.mean_) / sc.scale_).astype(np.float32)
    pos = {g: i for i, g in enumerate(nonstatic)}
    sub = df.iloc[nonstatic].reset_index(drop=True)
    return dict(df=sub, Z=Z, gidx=nonstatic, tr=np.array([pos[i] for i in tr_idx]), va=np.array([pos[i] for i in va_idx]),
                tr_subj=tr_s, va_subj=va_s, te_subj=te_s, nv=X.shape[2], sc=sc)


def worker(args):
    import cm_run
    import cm_split as S
    S.get_split = speed_split
    m, s, deadline = args
    return m, s, cm_run.run_job(m, s, "P", "all", deadline, tag=TAG)


def train(budget):
    import cm_run
    deadline = time.time() + budget
    pend = [(m, s, deadline) for s in SEEDS for m in MODELS if not os.path.exists(f"{cm_run.ROOT}/P_all/{m}_s{s}{TAG}/done.json")]
    print(len(pend), "pending", flush=True)
    with mp.get_context("spawn").Pool(2) as pool:
        for r in pool.imap_unordered(worker, pend[:int(os.environ.get("NJ", "2"))]):
            print(r, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(float(sys.argv[2]))


def evaluate(seed):
    """held-out vs in-distribution treadmill speeds; models canon_wp1, w0 (retrained without >= 1.5 m/s) and window PCA."""
    import torch
    import cm_h21 as H
    import cm_rep_data as D
    import baselines_lib as BL
    import cm_run
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import StandardScaler
    sp = speed_split(seed)
    df, Z = sp["df"], sp["Z"]
    ph, ok = H.phase_table(df)
    st = df.steady.values & ~df.trans.values & ok
    tm = df["mode"].values == 0
    fast = tm & (df.tspeed.values >= CUT)
    tr = np.where(st & df.subj_i.isin(sp["tr_subj"]).values & ~fast)[0][::2]
    te_s = df.subj_i.isin(sp["te_subj"]).values
    dfn, Wn = D.new_windows("P", sp["sc"])
    phn, okn = H.phase_table(dfn)
    stn = dfn.steady.values & ~dfn.trans.values & okn
    tmn = dfn["mode"].values == 0
    fastn = tmn & (dfn.tspeed.values >= CUT)
    sets = {
        "orig_fast": (Z, ph, np.where(st & te_s & fast)[0]), "orig_slow": (Z, ph, np.where(st & te_s & tm & ~fast)[0]),
        "new_fast": (Wn, phn, np.where(stn & fastn)[0]), "new_slow": (Wn, phn, np.where(stn & tmn & ~fastn)[0])}
    def tg(p):
        a = 2 * np.pi * p / 100.0
        return np.stack([np.sin(a), np.cos(a)], 1), a
    Ytr, _ = tg(ph[tr])
    trw = Z[sp["tr"]]
    feats = {}
    for m in MODELS:
        net = torch.load(f"{cm_run.ROOT}/P_all/{m}_s{seed}{TAG}/m.pt", weights_only=False)
        net.eval()
        def f(W, net=net):
            out = []
            with torch.no_grad():
                for s in range(0, len(W), 2048):
                    out.append(net.forward(torch.as_tensor(W[s:s + 2048]))[:, -1, :].numpy())
            return np.concatenate(out)
        feats[m] = f
    pca = BL.LINEAR["pca_win"](sp["nv"], 30).fit(trw)
    feats["pca_win"] = lambda W: np.concatenate([pca.embed(W[s:s + 4096]) for s in range(0, len(W), 4096)])
    res = {"seed": seed, "n_train": int(len(tr))}
    for m, f in feats.items():
        Xtr = f(Z[tr])
        sc = StandardScaler().fit(Xtr)
        rd = Ridge(alpha=1.0).fit(sc.transform(Xtr), Ytr)
        res[m] = {}
        for nm, (W, P_, idx) in sets.items():
            Y, ang = tg(P_[idx])
            pr = rd.predict(sc.transform(f(W[idx])))
            w = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(pr[:, 0], pr[:, 1]) - ang)))))
            res[m][nm] = dict(r2=float(np.mean([r2_score(Y[:, j], pr[:, j]) for j in range(2)])), mae_pct=float(w.mean() / 3.6), n=int(len(idx)))
    return res


def evaluate_all(budget):
    import cm_run
    os.makedirs(f"{HERE}/speed_eval", exist_ok=True)
    t0 = time.time()
    for s in SEEDS:
        f = f"{HERE}/speed_eval/s{s}.json"
        if os.path.exists(f):
            continue
        if not all(os.path.exists(f"{cm_run.ROOT}/P_all/{m}_s{s}{TAG}/done.json") for m in MODELS):
            print("seed", s, "not trained yet"); continue
        if time.time() - t0 > budget:
            print("budget"); break
        json.dump(evaluate(s), open(f, "w")); print("eval seed", s, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__" and sys.argv[1] == "eval":
    evaluate_all(float(sys.argv[2]))
