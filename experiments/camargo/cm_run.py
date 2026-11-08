import json
import logging
import os
import sys
import time

import numpy as np
import torch

logging.disable(logging.CRITICAL)
os.environ.setdefault("TQDM_DISABLE", "1")
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
HERE = f"{REPO}/experiments/camargo"
for p in (REPO, f"{REPO}/experiments/signfix_rerun", HERE):
    sys.path.insert(0, p)
import cm_split as S
import baselines_lib as BL
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset

T, NH, TOTAL, WARM, BS = 30, 64, 30, 15, 32
ROOT = f"{HERE}/runs"
RBM = {"canon": dict(wpm=0.01), "w0": dict(wpm=1.0, zero=True), "canon_wp1": dict(wpm=1.0),
       "wp1_pred": dict(wpm=1.0, pred=True), "w0_pred": dict(wpm=1.0, zero=True, pred=True)}
LAM_OVERRIDE = None


def lam_choice():
    if LAM_OVERRIDE is not None:
        return float(LAM_OVERRIDE)
    return float(json.load(open(f"{HERE}/lam_choice.json"))["lam"])
V.negative_particle = "sample"
V.grad_clip_norm = 1.0
LRS = json.load(open(f"{REPO}/experiments/signfix_rerun/baseline_lrs.json"))


def rbm_lr():
    p = f"{HERE}/lr_choice.json"
    return float(json.load(open(p))["lr"]) if os.path.exists(p) else 0.3


def dset(w):
    d = SFTemporalDataset()
    d.data_full, d.targets_full, d.seq_len, d.transform = np.ascontiguousarray(w), np.zeros(len(w)), T, None
    return d


def rbm_scores(m, x):
    import torch.nn.functional as F
    N, Tt, _ = x.shape
    fe, pe, re = [], [], []
    with torch.no_grad():
        h = m.h0.unsqueeze(0).expand(N, -1)
        xt = torch.as_tensor(x)
        for t in range(Tt):
            v = xt[:, t, :]
            fe.append(m.energy(v, h))
            prior = torch.sigmoid(F.linear(h, m.W_prime, m.b))
            pe.append(((v - F.linear(prior, m.W, m.a)) ** 2).sum(1))
            probs, _ = m.hidden_sampling(v, h)
            re.append(((v - F.linear(probs, m.W, m.a)) ** 2).sum(1))
            h = probs
    return {k: torch.stack(v, 1).mean(1).numpy() for k, v in (("fe", fe), ("pe", pe), ("re", re))}


def chunks(f, Z, n=2048):
    return np.concatenate([f(Z[s:s + n]) for s in range(0, len(Z), n)])


def feats(w):
    return np.concatenate([w.mean(1), w.std(1), w.min(1), w.max(1)], axis=1).astype(np.float32)


def lagged(w, k=5):
    N, Tt, C = w.shape
    X = np.stack([w[:, t - k:t].reshape(N, -1) for t in range(k, Tt)], 1)
    return X.reshape(-1, k * C), w[:, k:].reshape(-1, C)


def run_job(model, seed, inp, train, deadline, lr_override=None, tag=""):
    out = f"{ROOT}/{inp}_{train}/{model}_s{seed}{tag}"
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"):
        return "done"
    sp = S.get_split(seed, inp, modes=None if train == "all" else {0, 1})
    Z, tr, va = sp["Z"], sp["tr"], sp["va"]
    nv = sp["nv"]
    trw, vaw = Z[tr], Z[va]
    trw_s = trw[np.random.RandomState(seed).permutation(len(trw))]
    r = {"model": model, "seed": seed, "inp": inp, "train": train, "n_train": len(trw), "n_val": len(vaw)}
    extra = {}
    if model in RBM:
        cfg = RBM[model]
        lr = lr_override if lr_override is not None else rbm_lr()
        r["lr"] = lr
        trd = dset(trw_s)
        vad = dset(vaw)
        P, H = f"{out}/m.pt", f"{out}/h.json"
        if os.path.exists(H):
            h = json.load(open(H))
            m = torch.load(P, weights_only=False)
        else:
            torch.manual_seed(seed)
            if cfg.get("pred"):
                import cm_pred
                m = cm_pred.VPred(n_visible=nv, n_hidden=NH, learning_rate=lr)
                m.lam = lam_choice()
            else:
                m = V(n_visible=nv, n_hidden=NH, learning_rate=lr)
            if cfg.get("zero"):
                with torch.no_grad():
                    m.W_prime.zero_()
            for g in m.optimizer.param_groups:
                if any(p is m.W_prime for p in g["params"]):
                    g["lr"] = lr * cfg["wpm"]
            h = {"epoch": 0, "train": [], "val": [], "sig": []}
        for ep in range(h["epoch"], TOTAL):
            if time.time() > deadline:
                return "partial"
            m.sigma.requires_grad_(ep >= WARM)
            if cfg.get("zero"):
                m.W_prime.requires_grad_(False)
            try:
                m.fit(trd, batch_size=BS, epochs=1)
            except RuntimeError as ex:
                json.dump({**r, "diverged": True, "epoch": ep, "error": str(ex)[:120]}, open(f"{out}/done.json", "w"))
                return "diverged"
            with torch.no_grad():
                vm, _ = m.reconstruct(vad)
            h["epoch"] = ep + 1
            h["train"].append(float(m.history["mse"][-1]))
            h["val"].append(float(vm))
            h["sig"].append(float(m.sigma.mean()))
            torch.save(m, P + ".tmp")
            os.replace(P + ".tmp", P)
            json.dump(h, open(H + ".tmp", "w"))
            os.replace(H + ".tmp", H)
        r["train_mse_final"], r["val_mse_final"], r["sigma_mean"] = h["train"][-1], h["val"][-1], h["sig"][-1]
        m.eval()

        def embed(w):
            with torch.no_grad():
                return m.forward(torch.as_tensor(w)).mean(1).numpy()
        emb = chunks(embed, Z)
        sc = [rbm_scores(m, Z[s:s + 2048]) for s in range(0, len(Z), 2048)]
        extra = {k: np.concatenate([x[k] for x in sc]).astype(np.float32) for k in ("fe", "pe", "re")}
    elif model == "statfeat":
        emb = feats(Z)
    elif model == "ctrl":
        Xtr, Ytr = lagged(trw, 5)
        from sklearn.linear_model import Ridge
        ar5 = Ridge(alpha=1.0).fit(Xtr, Ytr)
        fr = trw.reshape(-1, nv)
        mu = fr.mean(0)
        Ci = np.linalg.inv(np.cov(fr.T) + 1e-3 * np.eye(nv))
        dd = (trw[:, 1:] - trw[:, :-1]).reshape(-1, nv)
        mud = dd.mean(0)
        Cd = np.linalg.inv(np.cov(dd.T) + 1e-3 * np.eye(nv))
        a5, mf, md = [], [], []
        for s in range(0, len(Z), 4096):
            w = Z[s:s + 4096]
            X, Y = lagged(w, 5)
            a5.append(((ar5.predict(X) - Y) ** 2).sum(1).reshape(len(w), -1).mean(1))
            d = w - mu
            mf.append(np.einsum("ntk,kl,ntl->nt", d, Ci, d).mean(1))
            q = (w[:, 1:] - w[:, :-1]) - mud
            md.append(np.einsum("ntk,kl,ntl->nt", q, Cd, q).mean(1))
        emb = np.zeros((len(Z), 1), np.float32)
        extra = {"ar5": np.concatenate(a5).astype(np.float32), "mahal_frame": np.concatenate(mf).astype(np.float32),
                 "mahal_diff": np.concatenate(md).astype(np.float32)}
    elif model in BL.LINEAR:
        wrap = BL.LINEAR[model](nv, T).fit(trw)
        emb = chunks(wrap.embed, Z)
        extra = {"err": chunks(lambda w: ((w - wrap.recon(w)) ** 2).sum(2).mean(1), Z)}
        r["val_mse_final"] = BL.window_sse(vaw, wrap.recon(vaw))
    else:
        lr = float(LRS.get(f"real:{model}", 1e-3))
        r["lr"] = lr
        P = f"{out}/ck.pt"
        torch.manual_seed(seed)
        net = BL.TORCH[model](nv, T)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        h = {"epoch": 0, "train": [], "val": []}
        if os.path.exists(P):
            ck = torch.load(P, weights_only=False)
            net.load_state_dict(ck["net"])
            opt.load_state_dict(ck["opt"])
            h = ck["h"]
        X = torch.as_tensor(trw_s)
        for ep in range(h["epoch"], TOTAL):
            if time.time() > deadline:
                return "partial"
            net.train()
            perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed * 1000 + ep))
            tot, nb = 0.0, 0
            for s in range(0, len(X), BS):
                xb = X[perm[s:s + BS]]
                rc, _ = net(xb)
                loss = ((rc - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss)
                nb += 1
            wrap = BL.TorchWrap(net)
            h["epoch"] = ep + 1
            h["train"].append(tot / nb)
            h["val"].append(BL.window_sse(vaw, wrap.recon(vaw)))
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "h": h}, P + ".tmp")
            os.replace(P + ".tmp", P)
        wrap = BL.TorchWrap(net)
        r["val_mse_final"] = h["val"][-1]
        emb = chunks(wrap.embed, Z)
        extra = {"err": chunks(lambda w: ((w - wrap.recon(w)) ** 2).sum(2).mean(1), Z)}
    np.save(f"{out}/emb.npy", emb.astype(np.float16) if emb.shape[1] > 1 else emb)
    for k, v in extra.items():
        np.save(f"{out}/{k}.npy", v)
    json.dump(r, open(f"{out}/done.json", "w"), indent=1)
    return "done"
