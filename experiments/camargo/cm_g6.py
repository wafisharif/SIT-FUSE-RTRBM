"""H19 (richer readout) and H20 (arrow of time). Usage: INP=P|S python3 cm_g6.py [h19|h20]"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, ".")
sys.path.insert(0, "../../src")
import logging; logging.disable(logging.CRITICAL)
import cm_split as S, cm_analyze as A
from sit_fuse_rtrbm.utils.analysis import window_scores, auroc
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
INP = os.environ.get("INP", "P"); WHICH = sys.argv[1]
OUT = f"g6_{WHICH}_{INP}.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}

def pooled(model, Z, n=2048):
    outs = []
    with torch.no_grad():
        for s in range(0, len(Z), n):
            h = model.forward(torch.as_tensor(Z[s:s + n]))
            outs.append(torch.cat([h.mean(1), h.std(1)], 1).numpy())
    return np.concatenate(outs)

def lagged(w, k=5):
    N, T, C = w.shape
    X = np.stack([w[:, t - k:t].reshape(N, -1) for t in range(k, T)], 1)
    return X.reshape(-1, k * C), w[:, k:].reshape(-1, C)

for seed in range(1, 11):
    if str(seed) in res: continue
    sp = S.get_split(seed, INP); Z = sp["Z"]; df = sp["df"]
    te = df.subj_i.isin(sp["te_subj"]).values & df.steady.values
    tr = df.subj_i.isin(sp["tr_subj"]).values
    r = {}
    if WHICH == "h19":
        model = torch.load(f"runs/{INP}_all/canon_s{seed}/m.pt", weights_only=False); model.eval()
        Ems = pooled(model, Z)
        Em = Ems[:, :64]
        mtr = tr & df.steady.values
        y = df["mode"].values
        r["m"] = A.h1_probe(Em, df, tr, te)
        r["ms"] = A.h1_probe(Ems, df, tr, te)
    else:
        rng = np.random.RandomState(300 + seed)
        idx = rng.choice(np.where(te)[0], min(1500, te.sum()), replace=False)
        x = Z[idx]; xr = np.ascontiguousarray(x[:, ::-1])
        for m in ("canon_wp1", "w0", "canon"):
            model = torch.load(f"runs/{INP}_all/{m}_s{seed}/m.pt", weights_only=False); model.eval()
            f = window_scores(model, x)["fe"]; fr = window_scores(model, xr)["fe"]
            r[m] = auroc(f, fr)
        trw = Z[sp["tr"]]
        Xtr, Ytr = lagged(trw); ar = Ridge(alpha=1.0).fit(Xtr, Ytr)
        def err(w):
            X, Y = lagged(w); return ((ar.predict(X) - Y) ** 2).sum(1).reshape(len(w), -1).mean(1)
        r["ar5"] = auroc(err(x), err(xr))
        pca = PCA(64).fit(trw.reshape(len(trw), -1))
        def perr(w):
            F = w.reshape(len(w), -1); return ((pca.inverse_transform(pca.transform(F)) - F) ** 2).sum(1)
        r["pca_win"] = auroc(perr(x), perr(xr))
    res[str(seed)] = r; json.dump(res, open(OUT, "w")); print(WHICH, INP, "seed", seed, r, flush=True)
