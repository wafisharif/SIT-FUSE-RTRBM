"""PREREGISTRATION_28 Part V: one sensor plus its own first difference (C1v: right thigh inclination, J1v: right hip
flexion). Same windows, recipe, seeds and estimator as batch 27; also the memory-use index for every canon_wp1 model.

usage:  GG_INPUT=SEG7 python3 gg28.py train SECONDS C1v:FOLD:MODEL ...
        GG_INPUT=G12  python3 gg28.py train SECONDS J1v:FOLD:MODEL ...
        GG_INPUT=SEG7 python3 gg28.py eval C1v FOLD ...      (-> gg/p28_<LEVEL>_f<fold>.json/.npz)
        GG_INPUT=SEG7 python3 gg28.py mi                     (memory index, SEG7 levels; run again with GG_INPUT=G12)
"""
import json
import os
import sys
import time

os.environ.setdefault("GG_INPUT", "SEG7")
os.environ.setdefault("GG_SELECT", "harmonic")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
import gg_run as GR
import gg27
import cm_lf_est as E
import cm_run as R
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator

OUT = GR.OUT
BASE = {"C1v": G.SEG_R_THIGH, "J1v": G.HIP_R}
LEVEL = "C1v" if GR.INPUT == "SEG7" else "J1v"
COL = BASE[LEVEL]


def augment(P, col=None):
    """(n, c) trial -> (n, 2): the base channel and its first difference (deg/frame, 0 at frame 0)."""
    x = np.asarray(P, np.float64)[:, COL if col is None else col]
    d = np.r_[0.0, np.diff(x)]
    return np.stack([x, d], 1).astype(np.float32)


def window_positions(subjects, fold):
    """(subject, trial index, window k) of the windows gg_run.windows keeps, in the same order and with the same cap draw."""
    rng = np.random.RandomState(1000 + fold)
    pos = []
    for s in subjects:
        trials = GR.subj(s)
        for mode in ("Tread", "Stair"):
            ps = []
            for i, tr in enumerate(trials):
                if tr["mode"] != mode:
                    continue
                for k in range(len(tr["P"]) // GR.T):
                    a, b = k * GR.T, (k + 1) * GR.T
                    w = tr["P"][a:b]
                    if tr["gap"][a:b].any() or w.std(0).mean() < 1.0 or np.abs(w).max() > GR.MAXABS or np.abs(np.diff(w, axis=0)).max() > 40:
                        continue
                    ps.append((s, i, k))
            if len(ps) > GR.CAP:
                ps = [ps[j] for j in np.sort(rng.choice(len(ps), GR.CAP, replace=False))]
            pos += ps
    return pos


def aug_windows(fold):
    trs, _ = GR.fold_subjects(fold)
    pos = window_positions(trs, fold)
    cache = {s: [augment(t["P"]) for t in GR.subj(s)] for s in trs}
    return np.stack([cache[s][i][k * GR.T:(k + 1) * GR.T] for s, i, k in pos]).astype(np.float32), pos


def scaler(fold):
    from sklearn.preprocessing import StandardScaler
    W, _ = aug_windows(fold)
    return StandardScaler().fit(W.reshape(-1, W.shape[2])), W


def model_dir(model, fold):
    return f"{OUT}/models_28/{LEVEL}/{model}_f{fold}"


def train(fold, model, deadline):
    out = model_dir(model, fold)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"):
        return "done"
    sc, W = scaler(fold)
    Z = ((W - sc.mean_) / sc.scale_).astype(np.float32)
    rs = np.random.RandomState(fold)
    va = Z[np.sort(rs.choice(len(Z), max(1, len(Z) // 10), replace=False))]
    trd, vad = R.dset(Z[np.random.RandomState(fold).permutation(len(Z))]), R.dset(va)
    P, H = f"{out}/m.pt", f"{out}/h.json"
    if os.path.exists(H):
        h = json.load(open(H)); m = torch.load(P, weights_only=False)
    else:
        torch.manual_seed(fold)
        m = R.V(n_visible=Z.shape[2], n_hidden=R.NH, learning_rate=0.3)
        if model == "w0":
            with torch.no_grad():
                m.W_prime.zero_()
        h = {"epoch": 0, "train": [], "val": [], "sig": [], "n_windows": int(len(Z)), "level": LEVEL, "base_col": COL}
    for ep in range(h["epoch"], R.TOTAL):
        if time.time() > deadline:
            return "partial"
        torch.manual_seed(fold * 1000 + ep)
        m.sigma.requires_grad_(ep >= R.WARM)
        if model == "w0":
            m.W_prime.requires_grad_(False)
        try:
            m.fit(trd, batch_size=R.BS, epochs=1)
        except RuntimeError as ex:
            json.dump({"model": model, "fold": fold, "level": LEVEL, "diverged": True, "epoch": ep, "error": str(ex)[:120]},
                      open(f"{out}/done.json", "w"))
            return "diverged"
        with torch.no_grad():
            vm, _ = m.reconstruct(vad)
        h["epoch"] = ep + 1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.detach().mean()))
        torch.save(m, P + ".tmp"); os.replace(P + ".tmp", P)
        json.dump(h, open(H + ".tmp", "w")); os.replace(H + ".tmp", H)
    json.dump({"model": model, "fold": fold, "level": LEVEL, "n_windows": h["n_windows"], "train_mse_final": h["train"][-1],
               "sigma_mean": h["sig"][-1], "wprime_absmax": float(m.W_prime.detach().abs().max())},
              open(f"{out}/done.json", "w"), indent=1)
    return "done"


def evaluate(fold):
    tag = f"p28_{LEVEL}_f{fold}"
    f_out = f"{OUT}/{tag}.json"
    if os.path.exists(f_out):
        return
    t0 = time.time()
    trs, tes = GR.fold_subjects(fold)
    sc, _ = scaler(fold)
    models = {k: torch.load(f"{model_dir(n, fold)}/m.pt", weights_only=False).eval() for k, n in (("RT", "canon_wp1"), ("RT0", "w0"))}
    TR = {s: [dict(t, P=augment(t["P"])) for t in GR.subj(s)] for s in trs + tes}
    res = {"fold": fold, "level": LEVEL, "base_col": COL, "train": trs, "test": tes, "est": {}}
    frames = {}

    def score(lab, phase_fn):
        tr_p = {s: phase_fn(s) for s in trs}
        P_ = np.concatenate([p[G.scored(t, "R", G.DECISION)] for s in trs for p, t in zip(tr_p[s], TR[s])])
        Y_ = np.concatenate([t["phR"][G.scored(t, "R", G.DECISION)] for s in trs for t in TR[s]])
        sg, dl = E.calibrate(P_, Y_)
        res["est"][lab] = {"_cal": [int(sg), float(dl)]}
        for s in tes:
            ps = phase_fn(s)
            idx = [G.scored(t, "R", None) for t in TR[s]]
            p = np.concatenate([q[i] for q, i in zip(ps, idx)]); y = np.concatenate([t["phR"][i] for t, i in zip(TR[s], idx)])
            g = np.concatenate([t["grp"][i] for t, i in zip(TR[s], idx)])
            e = E.circ_err_pct(E.apply_cal(p, sg, dl), y)
            res["est"][lab][s] = {"R": G.summarize(e, g)}
            frames[f"{lab}|{s}|err"] = e.astype(np.float32)
            if lab == "X":
                frames[f"{s}|grp"] = g
    for lab, kind in (("X", "RT"), ("X-w0", "RT0"), ("LIN", "LIN")):
        F = {s: GR.feats(kind, TR[s], sc, models.get(kind)) for s in trs + tes}
        Xs = np.concatenate([F[s][i][G.scored(t, "R", G.DECISION)] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        Xp = np.concatenate([F[s][i][G.scored(t, "R", G.DECISION) - 1] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0), select="harmonic")
        nF = Xs.shape[1] // 2
        Zarg = Xs[:, :nF] if kind == "LIN" else np.concatenate(
            [((t["P"] - sc.mean_) / sc.scale_)[G.scored(t, "R", G.DECISION)] for s in trs for t in TR[s]]).astype(np.float64)
        est.fit(Xs, Xp, scale=np.r_[np.ones(nF), Xs[:, nF:].std(0)] if kind == "LIN" else None, Z=Zarg)
        res.setdefault("pair_scores", {})[lab] = est.projector.pair_scores_
        score(lab, lambda s: [est.track(*est.raw_phase(x.astype(np.float64))) for x in F[s]])
        del F
    np.savez_compressed(f"{OUT}/{tag}.npz", **frames)
    json.dump(res, open(f_out + ".tmp", "w"), indent=1); os.replace(f_out + ".tmp", f_out)
    print(tag, "done", round(time.time() - t0), "s", flush=True)


# --------------------------------------------------------------------------------------------- memory-use index
def memory_index(model, trials, sc, frames_fn):
    """mean ||h_full - h_reset||^2 / total variance of h_full over the given frames (h_reset: previous state = h0)."""
    num, H = 0.0, []
    for t in trials:
        c = frames_fn(t)
        if not len(c):
            continue
        z = torch.as_tensor(((t["P"] - sc.mean_) / sc.scale_).astype(np.float32))
        with torch.no_grad():
            hf = model.forward(z[None])[0]
            hr, _ = model.hidden_sampling(z, model.h0.unsqueeze(0).expand(len(z), -1))
        hf, hr = hf.numpy()[c].astype(np.float64), hr.numpy()[c].astype(np.float64)
        num += ((hf - hr) ** 2).sum(); H.append(hf)
    H = np.concatenate(H)
    return float(num / len(H) / ((H - H.mean(0)) ** 2).sum(1).mean())


def mi_all():
    """MI per fold for every canon_wp1 (and, as a check, every w0) model of this input's levels."""
    levels = (["C7", "C4", "C2", "C1"] if GR.INPUT == "SEG7" else ["J12", "J7", "J2", "J1"]) + [LEVEL]
    f_out = f"{OUT}/p28_mi_{GR.INPUT}.json"
    res = {}
    for lv in levels:
        for fold in range(1, 6):
            trs, tes = GR.fold_subjects(fold)
            if lv == LEVEL:
                sc, _ = scaler(fold); mk = lambda P: augment(P); mdir = lambda n: model_dir(n, fold)
            else:
                cols = gg27.LEVELS[lv]; sc, _ = gg27.scaler(fold, cols); mk = lambda P, c=cols: np.ascontiguousarray(P[:, c])
                mdir = lambda n, l=lv: gg27.model_dir(l, n, fold)
            trials = [dict(t, P=mk(t["P"])) for s in tes for t in GR.subj(s)]
            for name in ("canon_wp1", "w0"):
                m = torch.load(f"{mdir(name)}/m.pt", weights_only=False).eval()
                res.setdefault(lv, {}).setdefault(name, []).append(memory_index(m, trials, sc, lambda t: G.scored(t, "R", G.DECISION)))
        print(lv, {k: np.round(v, 4).tolist() for k, v in res[lv].items()}, flush=True)
    json.dump(res, open(f_out, "w"), indent=1)


if __name__ == "__main__":
    os.environ["TQDM_DISABLE"] = "1"
    torch.set_num_threads(int(os.environ.get("GG27_THREADS", "2")))
    if sys.argv[1] == "train":
        dl = time.time() + float(sys.argv[2])
        for job in sys.argv[3:]:
            lv, fo, mo = job.split(":")
            assert lv == LEVEL, (lv, LEVEL)
            st = train(int(fo), mo, dl); print(job, st, flush=True)
            if st == "partial":
                break
    elif sys.argv[1] == "eval":
        assert sys.argv[2] == LEVEL
        for a in sys.argv[3:]:
            evaluate(int(a))
    elif sys.argv[1] == "mi":
        mi_all()
