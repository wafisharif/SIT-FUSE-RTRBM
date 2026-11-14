"""E3 baselines: one (model, seed) run. Resumable. env: MODEL, SEED, DATASET=real|synth, [NOISE], TIME_BUDGET_S, [LR], [OUTSUF].
Data split / scaling / windows / evaluation are copied from seed_run.py (real) and synth_run.py (synth) so results are directly comparable."""
import os, sys, json, time, glob
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, normalized_mutual_info_score as NMI
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from scipy.stats import entropy as sp_entropy
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, f"{REPO}/experiments/signfix_rerun")
import baselines_lib as BL, round2_common as R2

MODEL = os.environ["MODEL"]; SEED = int(os.environ["SEED"]); DS = os.environ.get("DATASET", "real"); BUDGET = int(os.environ.get("TIME_BUDGET_S", "100"))
NOISE = float(os.environ.get("NOISE", "0.2")); T = 20; TOTAL = 30; BS = 32
LRS = json.load(open("experiments/signfix_rerun/baseline_lrs.json")) if os.path.exists("experiments/signfix_rerun/baseline_lrs.json") else {}
LR = float(os.environ.get("LR", LRS.get(f"{DS}:{MODEL}", 1e-3)))
tag = f"{MODEL}_s{SEED}" if DS == "real" else f"{MODEL}_n{NOISE}_s{SEED}"
OUT = f"experiments/signfix_rerun/baselines/{DS}/{tag}{os.environ.get('OUTSUF', '')}"; os.makedirs(OUT, exist_ok=True); RES = f"{OUT}/result.json"
if os.path.exists(RES): print("ALREADY_DONE", MODEL, SEED); sys.exit(0)


def win(d):
    n = d.shape[0] - T + 1; return np.stack([d[i:i + T] for i in range(n)]).astype(np.float32)


if DS == "real":
    files = sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy")); np.random.seed(SEED); idx = np.random.permutation(len(files))
    ntr = int(.7 * len(files)); nv_ = int(.85 * len(files)); trf = [files[i] for i in idx[:ntr]]; vaf = [files[i] for i in idx[ntr:nv_]]; tef = [files[i] for i in idx[nv_:]]
    sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in trf]
    def build(fs):
        ws = [win(sc.transform(np.load(f).astype(np.float32))) for f in fs]
        return np.concatenate(ws), np.concatenate([np.linspace(0, 1, len(w)) for w in ws])
    trw, trph = build(trf); vaw, _ = build(vaf); tvw, tvph = build(trf + vaf); tew, teph = build(tef)
else:
    from synth_data import make_dataset
    eps, dirs, theta = make_dataset(SEED, NOISE)
    np.random.seed(SEED); idx = np.random.permutation(len(eps)); ntr = int(.7 * len(eps)); nv_ = int(.85 * len(eps))
    sets = {"tr": idx[:ntr], "va": idx[ntr:nv_], "te": idx[nv_:]}
    sc = StandardScaler(); [sc.partial_fit(eps[i]) for i in sets["tr"]]
    def build(ids):
        ws = [win(sc.transform(eps[i])) for i in ids]
        return np.concatenate(ws), np.concatenate([np.full(len(w), dirs[i]) for w, i in zip(ws, ids)]), np.concatenate([theta[i][T - 1:] for i in ids])
    trw, trlab, trth = build(sets["tr"]); vaw, _, _ = build(sets["va"]); tew, telab, teth = build(sets["te"])
NV = trw.shape[2]

st = time.time()
if DS == "synth" and MODEL in ("gru_clf", "rawmean"):
    # validity-gate controls for E1 (not autoencoders): rawmean = logistic on the window-mean raw frame (order-free);
    # gru_clf = GRU trained SUPERVISED on the direction label (oracle showing the label is decodable from window order).
    r = {"model": MODEL, "seed": SEED, "dataset": DS, "noise": NOISE}
    if MODEL == "rawmean":
        a_ = trw.mean(1); mu_, sd_ = a_.mean(0), a_.std(0) + 1e-8
        clf = LogisticRegression(C=1.0, max_iter=2000).fit((a_ - mu_) / sd_, trlab > 0)
        r["probe_direction_acc"] = float(clf.score((tew.mean(1) - mu_) / sd_, telab > 0))
    else:
        torch.manual_seed(SEED); rnn = torch.nn.GRU(NV, BL.D, batch_first=True); head = torch.nn.Linear(BL.D, 1)
        opt = torch.optim.Adam(list(rnn.parameters()) + list(head.parameters()), lr=1e-3); Xt = torch.as_tensor(trw); yt = torch.as_tensor((trlab > 0).astype(np.float32))
        for ep in range(15):
            perm = torch.randperm(len(Xt), generator=torch.Generator().manual_seed(SEED * 1000 + ep))
            for s in range(0, len(Xt), BS):
                b = perm[s:s + BS]; hs, _ = rnn(Xt[b]); lo = head(hs[:, -1]).squeeze(1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(lo, yt[b]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): lo = head(rnn(torch.as_tensor(tew))[0][:, -1]).squeeze(1)
        r["probe_direction_acc"] = float(((lo > 0).numpy() == (telab > 0)).mean())
    json.dump(r, open(RES, "w"), indent=1); print(f"[{MODEL} s{SEED} n{NOISE}] DONE dir={r['probe_direction_acc']:.3f}", flush=True); sys.exit(0)
if MODEL in BL.LINEAR:
    wrap = BL.LINEAR[MODEL](NV, T).fit(trw); h = {"epoch": 0, "val": []}; hist = None
else:
    P = f"{OUT}/ck.pt"; torch.manual_seed(SEED); net = BL.TORCH[MODEL](NV, T); opt = torch.optim.Adam(net.parameters(), lr=LR); h = {"epoch": 0, "train": [], "val": []}
    if os.path.exists(P):
        ck = torch.load(P, weights_only=False); net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); h = ck["h"]
    g = torch.Generator().manual_seed(SEED * 1000 + h["epoch"])
    X = torch.as_tensor(trw)
    for ep in range(h["epoch"], TOTAL):
        net.train(); perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(SEED * 1000 + ep)); tot = 0.0; nb = 0
        for s in range(0, len(X), BS):
            xb = X[perm[s:s + BS]]; rec, _ = net(xb); loss = ((rec - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); nb += 1
        wrap = BL.TorchWrap(net); vr = wrap.recon(vaw); h["epoch"] = ep + 1; h["train"].append(tot / nb); h["val"].append(BL.window_sse(vaw, vr))
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "h": h}, P + ".tmp"); os.replace(P + ".tmp", P)
        if time.time() - st > BUDGET and ep + 1 < TOTAL: print(f"[{MODEL} s{SEED}] ckpt {ep + 1}/{TOTAL} val={h['val'][-1]:.1f}", flush=True); sys.exit(0)
    wrap = BL.TorchWrap(net)

r = {"model": MODEL, "seed": SEED, "dataset": DS, "lr": None if MODEL in BL.LINEAR else LR}
if MODEL in BL.LINEAR: r["val_mse_final"] = BL.window_sse(vaw, wrap.recon(vaw))
else: r["val_mse_final"] = h["val"][-1]; r["train_loss_final"] = h["train"][-1]
rec = wrap.recon(tew); r["test_mse"] = BL.window_sse(tew, rec)
x = tew; var = x.reshape(-1, NV).var(0); err = ((x - rec) ** 2).reshape(-1, NV).mean(0); r2 = 1 - err / var
r["r2_median"] = float(np.median(r2)); r["r2_neg"] = int((r2 < 0).sum())
if DS == "real":
    etv = wrap.embed(tvw); ete = wrap.embed(tew)
    km = KMeans(10, n_init=20, random_state=SEED).fit(etv); a = km.labels_
    def ent(l): c = np.bincount(l, minlength=10) / len(l); return float(sp_entropy(c[c > 0]) / np.log(10))
    r["tv_sil"] = float(silhouette_score(etv, a, sample_size=5000, random_state=SEED)); r["tv_ent"] = ent(a); r["tv_min_cluster"] = int(np.bincount(a).min()); r["tv_max_cluster"] = int(np.bincount(a).max())
    ta = km.predict(ete); r["te_sil"] = float(silhouette_score(ete, ta, sample_size=5000, random_state=SEED)); r["te_ent"] = ent(ta)
    pc = PCA(2).fit(etv).explained_variance_ratio_; r["pc1"] = float(pc[0]); r["pc2"] = float(pc[1])
    G = {"qpos": range(0, 20), "qvel": range(20, 40), "tip": range(40, 43), "reach": range(43, 46), "act": range(46, 80)}
    r["r2_groups"] = {k: float(np.median([r2[i] for i in v])) for k, v in G.items()}
    def tg(w, ph):
        return {"phase": ph, "reach_mean": w[:, :, 43:46].mean((1, 2)), "reach_trend": w[:, -5:, 43:46].mean((1, 2)) - w[:, :5, 43:46].mean((1, 2)),
                "speed": np.abs(w[:, :, 20:40]).mean((1, 2)), "vel_change": np.abs(w[:, -5:, 20:40].mean(1) - w[:, :5, 20:40].mean(1)).mean(1),
                "vel_dir": w[:, :, 20:40].mean((1, 2)), "qvel_last": w[:, -1, 20:40]}
    ttr, tte = tg(tvw, tvph), tg(tew, teph); mu, sd = etv.mean(0), etv.std(0) + 1e-8
    r["probe_r2"] = {k: float(Ridge(alpha=1.0).fit((etv - mu) / sd, ttr[k]).score((ete - mu) / sd, tte[k])) for k in ttr}
    r["nmi_phase"] = float(NMI(np.digitize(tvph, np.linspace(0, 1, 11)[1:-1]), a))
    np.save(f"{OUT}/etv.npy", etv.astype(np.float16)); np.save(f"{OUT}/ete.npy", ete.astype(np.float16))
else:
    etr = wrap.embed(trw); ete = wrap.embed(tew); mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Z(etr), trlab > 0)
    r["probe_direction_acc"] = float(clf.score(Z(ete), telab > 0)); r["probe_direction_train_acc"] = float(clf.score(Z(etr), trlab > 0))
    for nm, f in (("cos", np.cos), ("sin", np.sin)):
        r[f"probe_{nm}_last_r2"] = float(Ridge(alpha=1.0).fit(Z(etr), f(trth)).score(Z(ete), f(teth)))
if MODEL == "gru_pred":
    r.update(R2.pred_metrics(tew, rec))
    for k, p in R2.reference_predictors(trw, tew).items(): r[f"ref_{k}_skill"] = R2.pred_metrics(tew, p)["pred_skill"]
if DS == "synth":  # order-sensitive reference: ridge-logistic on the raw flattened window (positive control for the label)
    pass
json.dump(r, open(RES + ".tmp", "w"), indent=1); os.replace(RES + ".tmp", RES)
try: os.remove(f"{OUT}/ck.pt")
except OSError: pass
print(f"[{MODEL} s{SEED}] DONE test_mse={r['test_mse']:.1f} r2_med={r['r2_median']:.3f} " + (f"dir={r.get('probe_direction_acc')}" if DS == "synth" else f"sil={r['tv_sil']:.3f}"), flush=True)
