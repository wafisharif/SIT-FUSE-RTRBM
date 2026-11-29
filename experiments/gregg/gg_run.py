"""PREREGISTRATION_24 (+ Amendments 1-2): external validation of the frozen estimator on the Gregg-lab dataset.
stages:  train FOLD MODEL   (MODEL in canon_wp1, w0; resumable, per-epoch reseed)
         eval FOLD          (-> gg/eval_f<fold>.json)
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CAM = f"{REPO}/experiments/camargo"
for p in (HERE, CAM, f"{REPO}/src", REPO, f"{REPO}/experiments/signfix_rerun"):
    sys.path.insert(0, p)
import gg_data as G
import cm_lf_est as E
import cm_run as R
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator

OUT = f"{HERE}/gg"
T, CAP = 30, 400
INPUT = os.environ.get("GG_INPUT", "G12")          # G12 (PREREGISTRATION_24) | SEG7 (PREREGISTRATION_25 Part F)
SCOREMASK = os.environ.get("GG_SCOREMASK", "own")  # own | SEG (Amendment F-1: score test frames with the SEG7 gap mask)
MAXABS = 120 if INPUT == "G12" else 180            # Amendment F-2
MODELS = f"{OUT}/models" if INPUT == "G12" else f"{OUT}/models_{INPUT}"
SELECT = os.environ.get("GG_SELECT", "dominant")   # PREREGISTRATION_26: dominant | harmonic
TAG = "" if (INPUT == "G12" and SCOREMASK == "own") else f"_{INPUT}_{SCOREMASK}"
if SELECT != "dominant":
    TAG += f"_{SELECT}"
AO_COL = G.HIP_R if INPUT == "G12" else G.SEG_R_THIGH
AO_LAB = "AO-hip" if INPUT == "G12" else "AO-thigh"


def subj(s):
    return G.subject(s) if INPUT == "G12" else G.subject_seg(s)


def subj_test(s):
    """test-subject trials; with SCOREMASK=SEG the gap mask is the combined G12+SEG7 mask (labels unchanged)."""
    trs = subj(s)
    if SCOREMASK == "SEG" and INPUT == "G12":
        trs = [dict(t, gap=t2["gap"]) for t, t2 in zip(trs, G.subject_seg(s))]
    return trs


def fold_subjects(fold):
    test = list(G.FOLDS[fold - 1])
    return [s for s in G.SUBJ if s not in test], test


def windows(subjects, fold):
    rng = np.random.RandomState(1000 + fold)
    W = []
    for s in subjects:
        for mode in ("Tread", "Stair"):
            ws = []
            for tr in subj(s):
                if tr["mode"] != mode:
                    continue
                for k in range(len(tr["P"]) // T):
                    a, b = k * T, (k + 1) * T
                    w = tr["P"][a:b]
                    if tr["gap"][a:b].any() or w.std(0).mean() < 1.0 or np.abs(w).max() > MAXABS or np.abs(np.diff(w, axis=0)).max() > 40:
                        continue
                    ws.append(w)
            ws = np.stack(ws)
            if len(ws) > CAP:
                ws = ws[np.sort(rng.choice(len(ws), CAP, replace=False))]
            W.append(ws)
    return np.concatenate(W).astype(np.float32)


def scaler(fold):
    from sklearn.preprocessing import StandardScaler
    trs, _ = fold_subjects(fold)
    W = windows(trs, fold)
    return StandardScaler().fit(W.reshape(-1, W.shape[2])), W


def train(fold, model, deadline):
    out = f"{MODELS}/{model}_f{fold}"
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"):
        return "done"
    sc, W = scaler(fold)
    Z = ((W - sc.mean_) / sc.scale_).astype(np.float32)
    rs = np.random.RandomState(fold)
    va = Z[np.sort(rs.choice(len(Z), max(1, len(Z) // 10), replace=False))]
    trw_s = Z[np.random.RandomState(fold).permutation(len(Z))]
    trd, vad = R.dset(trw_s), R.dset(va)
    P, H = f"{out}/m.pt", f"{out}/h.json"
    if os.path.exists(H):
        h = json.load(open(H)); m = torch.load(P, weights_only=False)
    else:
        torch.manual_seed(fold)
        m = R.V(n_visible=Z.shape[2], n_hidden=R.NH, learning_rate=0.3)
        if model == "w0":
            with torch.no_grad():
                m.W_prime.zero_()
        h = {"epoch": 0, "train": [], "val": [], "sig": [], "n_windows": int(len(Z))}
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
            json.dump({"model": model, "fold": fold, "diverged": True, "epoch": ep, "error": str(ex)[:120]}, open(f"{out}/done.json", "w"))
            return "diverged"
        with torch.no_grad():
            vm, _ = m.reconstruct(vad)
        h["epoch"] = ep + 1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.mean()))
        torch.save(m, P + ".tmp"); os.replace(P + ".tmp", P)
        json.dump(h, open(H + ".tmp", "w")); os.replace(H + ".tmp", H)
    json.dump({"model": model, "fold": fold, "n_windows": h["n_windows"], "train_mse_final": h["train"][-1],
               "sigma_mean": h["sig"][-1], "wprime_absmax": float(m.W_prime.detach().abs().max())}, open(f"{out}/done.json", "w"), indent=1)
    return "done"


def feats(kind, trials, sc, model, batch=16):
    Zs = [((t["P"] - sc.mean_) / sc.scale_).astype(np.float32) for t in trials]
    if kind == "LIN":
        return [np.concatenate([z, np.vstack([np.zeros((1, z.shape[1]), np.float32), np.diff(z, axis=0)])], 1) for z in Zs]
    out = [None] * len(Zs); order = np.argsort([len(z) for z in Zs])
    for b in range(0, len(order), batch):
        ids = order[b:b + batch]; L = max(len(Zs[i]) for i in ids)
        x = np.zeros((len(ids), L, Zs[ids[0]].shape[1]), np.float32)
        for j, i in enumerate(ids):
            x[j, :len(Zs[i])] = Zs[i]
        with torch.no_grad():
            h = model.forward(torch.as_tensor(x)).numpy()
        for j, i in enumerate(ids):
            out[i] = h[j, :len(Zs[i])]
    return out


def evaluate(fold):
    f_out = f"{OUT}/eval{TAG}_f{fold}.json"
    if os.path.exists(f_out):
        return
    torch.set_num_threads(2)
    t0 = time.time()
    trs, tes = fold_subjects(fold)
    sc, _ = scaler(fold)
    models = {k: torch.load(f"{MODELS}/{n}_f{fold}/m.pt", weights_only=False).eval() for k, n in (("RT", "canon_wp1"), ("RT0", "w0"))}
    res = {"fold": fold, "train": trs, "test": tes, "est": {}}
    TR = {s: (subj_test(s) if s in tes else subj(s)) for s in trs + tes}

    def score(lab, phase_fn, cal_s):
        """phase_fn(subj) -> list of per-trial phase arrays (radians, uncalibrated); calibrate on training subjects."""
        tr_p = {s: phase_fn(s) for s in trs}
        P_ = np.concatenate([p[G.scored(t, "R", G.DECISION)] for s in trs for p, t in zip(tr_p[s], TR[s])])
        Y_ = np.concatenate([t["phR"][G.scored(t, "R", G.DECISION)] for s in trs for t in TR[s]])
        sg, dl = E.calibrate(P_, Y_)
        res["est"][lab] = {"_cal": [int(sg), float(dl)]}
        for s in tes:
            ps = phase_fn(s); r = {}
            for key, start in (("R", G.START), ("R_start0", 0)):
                idx = [G.scored(t, "R", None, start) for t in TR[s]]
                p = np.concatenate([q[i] for q, i in zip(ps, idx)]); y = np.concatenate([t["phR"][i] for t, i in zip(TR[s], idx)])
                g = np.concatenate([t["grp"][i] for t, i in zip(TR[s], idx)])
                r[key] = G.summarize(E.circ_err_pct(E.apply_cal(p, sg, dl), y), g)
            res["est"][lab][s] = r
    # ---- pipeline estimators (library class)
    for lab, kind in (("X", "RT"), ("X-w0", "RT0"), ("LIN", "LIN")):
        F = {s: feats(kind, TR[s], sc, models.get(kind)) for s in trs + tes}
        Xs = np.concatenate([F[s][i][G.scored(t, "R", G.DECISION)] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        Xp = np.concatenate([F[s][i][G.scored(t, "R", G.DECISION) - 1] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        nC = Xs.shape[1] // 2
        est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0), select=SELECT)
        Zarg = None
        if SELECT == "harmonic":   # channels to explain: the model's standardised inputs (RT) or the frame half (LIN)
            Zarg = Xs[:, :nC] if kind == "LIN" else np.concatenate(
                [((t["P"] - sc.mean_) / sc.scale_)[G.scored(t, "R", G.DECISION)] for s in trs for t in TR[s]]).astype(np.float64)
        est.fit(Xs, Xp, scale=np.r_[np.ones(nC), Xs[:, nC:].std(0)] if kind == "LIN" else None, Z=Zarg)
        res.setdefault("pair_scores", {})[lab] = est.projector.pair_scores_
        score(lab, lambda s: [est.track(*est.raw_phase(x.astype(np.float64))) for x in F[s]], None)
        del F
    # ---- AO-hip and AO-fused (frozen gains)
    allP = np.concatenate([t["P"] for s in trs for t in TR[s]]).astype(np.float64)
    mu, sd = allP.mean(0), allP.std(0)
    nch = allP.shape[1]
    ao_ch = {s: [np.stack([E.ao((t["P"][:, j] - mu[j]) / sd[j], 4.0, 2.0)[0] for j in range(nch)], 1) for t in TR[s]] for s in trs + tes}
    score(AO_LAB, lambda s: [a[:, AO_COL] for a in ao_ch[s]], None)
    cal = []
    for j in range(nch):
        P_ = np.concatenate([a[G.scored(t, "R", G.DECISION), j] for s in trs for a, t in zip(ao_ch[s], TR[s])])
        Y_ = np.concatenate([t["phR"][G.scored(t, "R", G.DECISION)] for s in trs for t in TR[s]])
        cal.append(E.calibrate(P_, Y_))

    def fused(s):
        out = []
        for a in ao_ch[s]:
            z = sum(np.exp(1j * E.apply_cal(a[:, j], *cal[j])) for j in range(nch))
            out.append(np.mod(np.angle(z), 2 * np.pi))
        return out
    score("AO-fused", fused, None)
    res["ao_fused_channel_cal"] = [[int(a), float(b)] for a, b in cal]
    json.dump(res, open(f_out + ".tmp", "w"), indent=1); os.replace(f_out + ".tmp", f_out)
    print("fold", fold, "eval done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    os.makedirs(MODELS, exist_ok=True)
    os.environ["TQDM_DISABLE"] = "1"
    torch.set_num_threads(2)
    if sys.argv[1] == "train":
        dl = time.time() + float(sys.argv[2])
        for job in sys.argv[3:]:
            fo, mo = job.split(":")
            st = train(int(fo), mo, dl); print(job, st, flush=True)
            if st == "partial":
                break
    elif sys.argv[1] == "eval":
        for a in sys.argv[2:]:
            evaluate(int(a))
