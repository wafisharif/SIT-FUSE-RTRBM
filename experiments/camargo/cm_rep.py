"""Frozen-model embedding / scoring of arbitrary windows for the replication (PREREGISTRATION_7_phase.md)."""
import logging
import os
import sys

import numpy as np
import torch

logging.disable(logging.CRITICAL)
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
HERE = f"{REPO}/experiments/camargo"
for p in (REPO, f"{REPO}/experiments/signfix_rerun", HERE):
    sys.path.insert(0, p)
import baselines_lib as BL
import cm_run as R
import cm_split as S
from sklearn.linear_model import Ridge

T = R.T
ALL_MODELS = ["canon", "canon_wp1", "w0", "statfeat", "pca_frame", "pca_win", "mlp_ae", "gru_ae"]


class Frozen:
    def __init__(self, inp, train, seed):
        self.inp, self.train, self.seed = inp, train, seed
        self.sp = S.get_split(seed, inp, None if train == "all" else {0, 1})
        self.sc = self.sp["sc"]
        self.Z = self.sp["Z"]
        self.trw = self.Z[self.sp["tr"]]
        self.nv = self.sp["nv"]
        self.dir = f"{R.ROOT}/{inp}_{train}"
        self._fit = {}

    def _path(self, model, f):
        return f"{self.dir}/{model}_s{self.seed}/{f}"

    def wrap(self, model):
        if model in self._fit:
            return self._fit[model]
        if model in BL.LINEAR:
            w = BL.LINEAR[model](self.nv, T).fit(self.trw)
        else:
            net = BL.TORCH[model](self.nv, T)
            net.load_state_dict(torch.load(self._path(model, "ck.pt"), weights_only=False)["net"])
            w = BL.TorchWrap(net)
        self._fit[model] = w
        return w

    def rbm(self, model):
        k = ("rbm", model)
        if k not in self._fit:
            m = torch.load(self._path(model, "m.pt"), weights_only=False)
            m.eval()
            self._fit[k] = m
        return self._fit[k]

    def embed(self, model, W):
        if model in R.RBM:
            m = self.rbm(model)

            def f(w):
                with torch.no_grad():
                    return m.forward(torch.as_tensor(w)).mean(1).numpy()
            return R.chunks(f, W)
        if model == "statfeat":
            return R.feats(W)
        return R.chunks(self.wrap(model).embed, W)

    def hidden_seq(self, model, W, ts):
        m = self.rbm(model)
        out = []
        with torch.no_grad():
            for s in range(0, len(W), 2048):
                out.append(m.forward(torch.as_tensor(W[s:s + 2048]))[:, ts, :].numpy())
        return np.concatenate(out).astype(np.float32)

    def ctrl_fit(self):
        if "ctrl" in self._fit:
            return self._fit["ctrl"]
        trw, nv = self.trw, self.nv
        Xtr, Ytr = R.lagged(trw, 5)
        ar5 = Ridge(alpha=1.0).fit(Xtr, Ytr)
        fr = trw.reshape(-1, nv)
        mu = fr.mean(0)
        Ci = np.linalg.inv(np.cov(fr.T) + 1e-3 * np.eye(nv))
        dd = (trw[:, 1:] - trw[:, :-1]).reshape(-1, nv)
        mud = dd.mean(0)
        Cd = np.linalg.inv(np.cov(dd.T) + 1e-3 * np.eye(nv))
        self._fit["ctrl"] = (ar5, mu, Ci, mud, Cd)
        return self._fit["ctrl"]

    def score(self, kind, W):
        """novelty scores: fe/pe/re (canon), err (pca_win/mlp_ae/gru_ae), ar5/mahal_frame/mahal_diff (ctrl)."""
        if kind.startswith("canon:"):
            m = self.rbm("canon")
            sc = [R.rbm_scores(m, W[s:s + 2048]) for s in range(0, len(W), 2048)]
            return np.concatenate([x[kind.split(":")[1]] for x in sc]).astype(np.float32)
        if kind.startswith("ctrl:"):
            ar5, mu, Ci, mud, Cd = self.ctrl_fit()
            a5, mf, md = [], [], []
            for s in range(0, len(W), 4096):
                w = W[s:s + 4096]
                X, Y = R.lagged(w, 5)
                a5.append(((ar5.predict(X) - Y) ** 2).sum(1).reshape(len(w), -1).mean(1))
                d = w - mu
                mf.append(np.einsum("ntk,kl,ntl->nt", d, Ci, d).mean(1))
                q = (w[:, 1:] - w[:, :-1]) - mud
                md.append(np.einsum("ntk,kl,ntl->nt", q, Cd, q).mean(1))
            k = kind.split(":")[1]
            return np.concatenate({"ar5": a5, "mahal_frame": mf, "mahal_diff": md}[k]).astype(np.float32)
        w = self.wrap(kind)
        return R.chunks(lambda x: ((x - w.recon(x)) ** 2).sum(2).mean(1), W)
