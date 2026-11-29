"""PREREGISTRATION_25 Parts A, D, E, B/C on the Gregg data (G12 input).
usage: python3 gg25.py aotune FOLD...   -> gg/p25A_f<fold>.json
       python3 gg25.py sizes FOLD...    (Part D; trains/evaluates n = 2, 4, 6) -> gg/p25D_f<fold>.json
       python3 gg25.py run FOLD...      (Part E running) -> gg/p25E_f<fold>.json
       python3 gg25.py bc FOLD...       (left leg + per-participant offset) -> gg/p25BC_f<fold>.json"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
import gg_run as GR
import cm_lf_est as E
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator

OUT = GR.OUT
GRID = [(a, b) for a in (0.5, 1, 2, 4, 8) for b in (0.5, 1, 2, 4, 8)]


def per_subject_overall(phases, trials, sg, dl, side="R"):
    idx = [G.scored(t, side, None) for t in trials]
    p = np.concatenate([q[i] for q, i in zip(phases, idx)]); y = np.concatenate([t["ph" + side][i] for t, i in zip(trials, idx)])
    g = np.concatenate([t["grp"][i] for t, i in zip(trials, idx)])
    return G.summarize(E.circ_err_pct(E.apply_cal(p, sg, dl), y), g)


def cal_on(phases_by_s, TR, subjects, side="R"):
    P_ = np.concatenate([q[G.scored(t, side, G.DECISION)] for s in subjects for q, t in zip(phases_by_s[s], TR[s])])
    Y_ = np.concatenate([t["ph" + side][G.scored(t, side, G.DECISION)] for s in subjects for t in TR[s]])
    return E.calibrate(P_, Y_)


def aotune(fold):
    f_out = f"{OUT}/p25A_f{fold}.json"
    if os.path.exists(f_out):
        return
    t0 = time.time(); trs, tes = GR.fold_subjects(fold)
    TR = {s: G.subject(s) for s in trs + tes}
    allP = np.concatenate([t["P"] for s in trs for t in TR[s]]).astype(np.float64); mu, sd = allP.mean(0), allP.std(0)
    j = G.HIP_R; grid_res = []
    for tw, ta in GRID:
        ph = {s: [E.ao((t["P"][:, j] - mu[j]) / sd[j], tw, ta)[0] for t in TR[s]] for s in trs + tes}
        sg, dl = cal_on(ph, TR, trs)
        tr_err = float(np.mean([per_subject_overall(ph[s], TR[s], sg, dl)["ALL"][0] for s in trs]))
        grid_res.append(dict(tw=tw, ta=ta, train_overall=tr_err, cal=[int(sg), float(dl)],
                             test={s: per_subject_overall(ph[s], TR[s], sg, dl) for s in tes}))
    best = min(grid_res, key=lambda r: r["train_overall"])
    res = {"fold": fold, "selected": [best["tw"], best["ta"]], "grid_train": [[r["tw"], r["ta"], r["train_overall"]] for r in grid_res],
           "AO-tuned": best["test"]}
    # AO-fused with the tuned gains (reported)
    ph12 = {s: [np.stack([E.ao((t["P"][:, c] - mu[c]) / sd[c], best["tw"], best["ta"])[0] for c in range(12)], 1) for t in TR[s]] for s in trs + tes}
    cals = [cal_on({s: [a[:, c] for a in ph12[s]] for s in trs}, TR, trs) for c in range(12)]
    fused = {s: [np.mod(np.angle(sum(np.exp(1j * E.apply_cal(a[:, c], *cals[c])) for c in range(12))), 2 * np.pi) for a in ph12[s]] for s in trs + tes}
    sgf, dlf = cal_on(fused, TR, trs)      # same second calibration as AO-fused in gg_run.evaluate
    res["AO-fused-tuned"] = {s: per_subject_overall(fused[s], TR[s], sgf, dlf) for s in tes}
    json.dump(res, open(f_out, "w"), indent=1)
    print("fold", fold, "AO tuned", res["selected"], round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------------------------------------ shared X fit
def fit_X(fold, kind="RT", train_subj=None, model_path=None, sc=None):
    """re-creates the frozen pipeline exactly as gg_run.evaluate (plane on training participants' scored decision
    frames). Returns (estimator, feature function)."""
    trs = train_subj or GR.fold_subjects(fold)[0]
    if sc is None:
        sc, _ = GR.scaler(fold)
    m = None
    if kind != "LIN":
        m = torch.load(model_path or f"{GR.MODELS}/{'canon_wp1' if kind == 'RT' else 'w0'}_f{fold}/m.pt", weights_only=False).eval()
    ff = lambda trials: GR.feats(kind, trials, sc, m)
    Xs, Xp = [], []
    for s in trs:
        TRs = G.subject(s); F = ff(TRs)
        for i, t in enumerate(TRs):
            c = G.scored(t, "R", G.DECISION)
            Xs.append(F[i][c]); Xp.append(F[i][c - 1])
    Xs, Xp = np.concatenate(Xs).astype(np.float64), np.concatenate(Xp).astype(np.float64)
    nC = Xs.shape[1] // 2
    est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0))
    est.fit(Xs, Xp, scale=np.r_[np.ones(nC), Xs[:, nC:].std(0)] if kind == "LIN" else None)
    return est, ff


def tracked(est, F):
    return [est.track(*est.raw_phase(x.astype(np.float64))) for x in F]


# ------------------------------------------------------------------------------------------------ Part D
def _windows_cap(subjects, fold):
    rng = np.random.RandomState(1000 + fold); W = []
    for s in subjects:
        for mode in ("Tread", "Stair"):
            ws = []
            for tr in G.subject(s):
                if tr["mode"] != mode:
                    continue
                for k in range(len(tr["P"]) // GR.T):
                    a, b = k * GR.T, (k + 1) * GR.T; w = tr["P"][a:b]
                    if tr["gap"][a:b].any() or w.std(0).mean() < 1.0 or np.abs(w).max() > 120 or np.abs(np.diff(w, axis=0)).max() > 40:
                        continue
                    ws.append(w)
            ws = np.stack(ws)
            if len(ws) > GR.CAP:
                ws = ws[np.sort(rng.choice(len(ws), GR.CAP, replace=False))]
            W.append(ws)
    return np.concatenate(W).astype(np.float32)


def sizes_train(fold, n, deadline):
    """canon_wp1 trained on the first n participants of the fold's training list (same recipe as gg_run.train)."""
    from sklearn.preprocessing import StandardScaler
    import cm_run as R
    out = f"{OUT}/models_n{n}/canon_wp1_f{fold}"; os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"):
        return "done"
    sub = GR.fold_subjects(fold)[0][:n]
    W = _windows_cap(sub, fold); sc = StandardScaler().fit(W.reshape(-1, W.shape[2]))
    Z = ((W - sc.mean_) / sc.scale_).astype(np.float32)
    va = Z[np.sort(np.random.RandomState(fold).choice(len(Z), max(1, len(Z) // 10), replace=False))]
    trd, vad = R.dset(Z[np.random.RandomState(fold).permutation(len(Z))]), R.dset(va)
    P, H = f"{out}/m.pt", f"{out}/h.json"
    if os.path.exists(H):
        h = json.load(open(H)); m = torch.load(P, weights_only=False)
    else:
        torch.manual_seed(fold); m = R.V(n_visible=Z.shape[2], n_hidden=R.NH, learning_rate=0.3)
        h = {"epoch": 0, "train": [], "val": [], "sig": [], "n_windows": int(len(Z)), "subjects": sub}
    for ep in range(h["epoch"], R.TOTAL):
        if time.time() > deadline:
            return "partial"
        torch.manual_seed(fold * 1000 + ep); m.sigma.requires_grad_(ep >= R.WARM)
        m.fit(trd, batch_size=R.BS, epochs=1)
        with torch.no_grad():
            vm, _ = m.reconstruct(vad)
        h["epoch"] = ep + 1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.mean()))
        torch.save(m, P + ".tmp"); os.replace(P + ".tmp", P); json.dump(h, open(H + ".tmp", "w")); os.replace(H + ".tmp", H)
    json.dump({"fold": fold, "n": n, "subjects": sub, "n_windows": h["n_windows"], "train_mse_final": h["train"][-1]}, open(f"{out}/done.json", "w"))
    return "done"


def sizes_eval(fold):
    from sklearn.preprocessing import StandardScaler
    f_out = f"{OUT}/p25D_f{fold}.json"
    if os.path.exists(f_out):
        return
    trs, tes = GR.fold_subjects(fold); res = {"fold": fold, "X": {}}
    for n in (2, 4, 6):
        sub = trs[:n]; W = _windows_cap(sub, fold); sc = StandardScaler().fit(W.reshape(-1, W.shape[2]))
        est, ff = fit_X(fold, "RT", train_subj=sub, model_path=f"{OUT}/models_n{n}/canon_wp1_f{fold}/m.pt", sc=sc)
        TR = {s: G.subject(s) for s in sub + tes}; ph = {s: tracked(est, ff(TR[s])) for s in sub + tes}
        sg, dl = cal_on(ph, TR, sub)
        res["X"][str(n)] = {s: per_subject_overall(ph[s], TR[s], sg, dl) for s in tes}
    json.dump(res, open(f_out, "w"), indent=1); print("fold", fold, "sizes eval done", flush=True)


# ------------------------------------------------------------------------------------------------ Part E (running)
def run_trials(subj):
    import h5py
    f_c = f"{G.CACHE}/run_{subj}.npz.pkl"
    if os.path.exists(f_c):
        import pickle
        return pickle.load(open(f_c, "rb"))
    from scipy.signal import resample_poly
    f = h5py.File(G.MAT, "r"); S = f["Streaming"][subj]; out = []
    for tn in S["Run"].keys():
        tr = S["Run"][tn]; ja = tr["jointAngles"]
        if any(j not in ja.keys() for j in G.JOINTS):
            continue
        raw = np.concatenate([ja[j][()].T for j in G.JOINTS], 1).astype(np.float64); gap = G.gaps100(raw)
        cols = [3 * G.JOINTS.index(j) + c for j, c in G.G12]
        Xi = G.interp_gaps(raw[:, cols], gap)
        if Xi is None:
            continue
        X60 = resample_poly(Xi, 3, 5, axis=0); n60 = len(X60)
        g60 = G.long_gap_mask(gap)[np.minimum(np.round(np.arange(n60) * 5 / 3).astype(int), len(gap) - 1)]
        rhs = tr["events"]["RHS"][()].ravel()
        old = G.SMIN; G.SMIN = 0.3
        phR = G.phase_from_strides(list(zip(rhs[:-1], rhs[1:])), n60)
        G.SMIN = old
        grp = np.full(n60, -1, np.int8); grp[np.isfinite(phR)] = 0       # running stored in slot 0 for scoring helpers
        out.append(dict(subj=subj, trial=f"Run__{tn}", mode="Run", P=X60.astype(np.float32), phR=phR, phL=np.full(n60, np.nan),
                        grp=grp, gap=g60))
    import pickle
    pickle.dump(out, open(f_c, "wb"), protocol=4)
    return out


def running(fold):
    f_out = f"{OUT}/p25E_f{fold}.json"
    if os.path.exists(f_out):
        return
    trs, tes = GR.fold_subjects(fold); ev = json.load(open(f"{OUT}/eval_f{fold}.json"))
    est, ff = fit_X(fold, "RT")
    RUN = {s: run_trials(s) for s in trs + tes}
    allP = np.concatenate([t["P"] for s in trs for t in G.subject(s)]).astype(np.float64); mu, sd = allP.mean(0), allP.std(0)
    phX = {s: tracked(est, ff(RUN[s])) for s in trs + tes}
    phA = {s: [E.ao((t["P"][:, G.HIP_R] - mu[G.HIP_R]) / sd[G.HIP_R], 4.0, 2.0)[0] for t in RUN[s]] for s in trs + tes}
    res = {"fold": fold}
    for lab, ph, walk_cal in (("X", phX, ev["est"]["X"]["_cal"]), ("AO-hip", phA, ev["est"]["AO-hip"]["_cal"])):
        run_cal = cal_on(ph, RUN, trs)
        res[lab] = {"walk_cal": {s: per_subject_overall(ph[s], RUN[s], *walk_cal)["LG"] for s in tes},
                    "run_cal": {s: per_subject_overall(ph[s], RUN[s], *run_cal)["LG"] for s in tes}}
    json.dump(res, open(f_out, "w"), indent=1); print("fold", fold, "running done", flush=True)


# ------------------------------------------------------------------------------------------------ Parts B/C
def bc(fold):
    f_out = f"{OUT}/p25BC_f{fold}.json"
    if os.path.exists(f_out):
        return
    trs, tes = GR.fold_subjects(fold); ev = json.load(open(f"{OUT}/eval_f{fold}.json"))
    TR = {s: G.subject(s) for s in trs + tes}
    est, ff = fit_X(fold, "RT")
    phX = {s: tracked(est, ff(TR[s])) for s in trs + tes}
    allP = np.concatenate([t["P"] for s in trs for t in TR[s]]).astype(np.float64); mu, sd = allP.mean(0), allP.std(0)
    phA = {s: [E.ao((t["P"][:, G.HIP_R] - mu[G.HIP_R]) / sd[G.HIP_R], 4.0, 2.0)[0] for t in TR[s]] for s in trs + tes}
    res = {"fold": fold, "check_X_cal_R": [list(cal_on(phX, TR, trs)), ev["est"]["X"]["_cal"]]}
    for lab, ph in (("X", phX), ("AO-hip", phA)):
        sgL, dlL = cal_on(ph, TR, trs, side="L")
        res.setdefault(lab, {})["L"] = {s: per_subject_overall(ph[s], TR[s], sgL, dlL, side="L") for s in tes}
        sg, dl = ev["est"][lab]["_cal"]; off = {}
        for s in tes:
            # first 10 right strides in file order (decision frames), sign kept, offset refit; score the rest
            idx = [G.scored(t, "R", G.DECISION) for t in TR[s]]
            P_ = np.concatenate([q[i] for q, i in zip(ph[s], idx)]); Y_ = np.concatenate([t["phR"][i] for t, i in zip(TR[s], idx)])
            g_ = np.concatenate([t["grp"][i] for t, i in zip(TR[s], idx)]); tri = np.concatenate([np.full(len(i), k) for k, i in enumerate(idx)])
            rs = np.where((np.diff(Y_) < -50) & (tri[1:] == tri[:-1]))[0] + 1
            if len(rs) < 10:
                continue
            cut = rs[9]; _, d2 = E.calibrate(P_[:cut + 1], Y_[:cut + 1], signs=(sg,))
            off[s] = G.summarize(E.circ_err_pct(E.apply_cal(P_[cut + 1:], sg, d2), Y_[cut + 1:]), g_[cut + 1:])
        res[lab]["R_subjoff"] = off
    json.dump(res, open(f_out, "w"), indent=1); print("fold", fold, "bc done", flush=True)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "sizes_train":
        dl = time.time() + float(sys.argv[2])
        for job in sys.argv[3:]:
            fo, n = job.split(":"); r = sizes_train(int(fo), int(n), dl); print(job, r, flush=True)
            if r == "partial":
                break
    else:
        for a in sys.argv[2:]:
            {"aotune": aotune, "sizes": sizes_eval, "run": running, "bc": bc}[st](int(a))
