"""Batch 21 (PREREGISTRATION_21 + Amendments 1-2): label-free gait phase pilot.

stages (run in order):
  psi  SUBJ...      label-free baseline phases (PP-vel, PP-int, AO x 16 grid) at candidate frames -> lf/psi_<subj>.npz
  dev               calibrate on AB06-AB14, pick AO grid point and BL*, write lf/frozen.json (development only)
  base              apply frozen calibrations to AB15-AB30 -> lf/base.json
  rbm  SEED...      frozen RTRBM / PCA / supervised readouts for one split -> lf/rbm_s<seed>.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cm_lf_data as D
import cm_lf_est as E

OUT = f"{HERE}/lf"
if os.environ.get("LF_SANITY") == "1":     # code-path check on AB06 only (development subject), separate folder
    OUT = f"{HERE}/lf_sanity"
    D.CONF = ["AB06"]
    D.DEV = ["AB06"]
GRID = [(tw, ta) for tw in (0.5, 1.0, 2.0, 4.0) for ta in (0.5, 1.0, 2.0, 4.0)]
AO_NAMES = [f"AO_w{tw}_a{ta}" for tw, ta in GRID]
BASE_NAMES = ["PP-vel", "PP-int"] + AO_NAMES


def cand(tr):
    """candidate frames: t % 5 == 0, t >= 120, group >= 0 (superset of the R and L scored frames)."""
    t = np.arange(len(tr["grp"]))
    return np.where((t % D.STEP == 0) & (t >= D.START) & (tr["grp"] >= 0))[0]


# ---------------------------------------------------------------------------------------------- frame tables
def frame_table(subj):
    """per-subject candidate-frame table: trial index, frame t, group, phR, phL (trial order = sorted file order)."""
    rows = {k: [] for k in ("tri", "t", "grp", "phR", "phL")}
    for i, tr in enumerate(D.subject(subj)):
        c = cand(tr)
        rows["tri"].append(np.full(len(c), i)); rows["t"].append(c); rows["grp"].append(tr["grp"][c])
        rows["phR"].append(tr["phR"][c]); rows["phL"].append(tr["phL"][c])
    return {k: np.concatenate(v) for k, v in rows.items()}


def theta_stats():
    """pooled mean/SD of the right hip angle over all frames of AB06-AB14 (Amendment 1)."""
    f = f"{OUT}/theta_stats.json"
    if os.path.exists(f):
        return json.load(open(f))
    s = n = ss = 0.0
    for subj in D.DEV:
        for tr in D.subject(subj):
            x = tr["theta"]; s += x.sum(); ss += (x ** 2).sum(); n += len(x)
    m = s / n
    out = dict(mean=m, sd=float(np.sqrt(ss / n - m ** 2)), n=int(n))
    json.dump(out, open(f, "w"), indent=1)
    return out


def stage_psi(subjects):
    st = theta_stats()
    for subj in subjects:
        f = f"{OUT}/psi_{subj}.npz"
        if os.path.exists(f):
            continue
        t0 = time.time()
        res = {k: [] for k in BASE_NAMES}; clamps = {k: 0 for k in AO_NAMES}
        for tr in D.subject(subj):
            c = cand(tr); th = tr["theta"]
            res["PP-vel"].append(E.pp_vel(th)[c]); res["PP-int"].append(E.pp_int(th)[c])
            z = (th - st["mean"]) / st["sd"]
            for name, (tw, ta) in zip(AO_NAMES, GRID):
                p, ncl = E.ao(z, tw, ta)
                res[name].append(p[c]); clamps[name] += int(ncl)
        np.savez(f + ".tmp.npz", **{k: np.concatenate(v) for k, v in res.items()},
                 clamps=np.array([clamps[k] for k in AO_NAMES]))
        os.replace(f + ".tmp.npz", f)
        print(subj, "psi done", round(time.time() - t0, 1), "s", flush=True)


# ---------------------------------------------------------------------------------------------- summaries
def mask(ft, side, decision_only):
    m = np.isfinite(ft["ph" + side])
    if decision_only:
        m &= np.isin(ft["grp"], D.DECISION)
    return m


def summarize(err, grp):
    """{group: [mean, median, n]} over the 8 groups plus 'ALL' (decision groups pooled, frame-weighted)."""
    out = {}
    for gi, g in enumerate(D.GROUPS):
        e = err[grp == gi]
        out[g] = [float(e.mean()), float(np.median(e)), int(len(e))] if len(e) else [None, None, 0]
    e = err[np.isin(grp, D.DECISION)]
    out["ALL"] = [float(e.mean()), float(np.median(e)), int(len(e))]
    return out


def first10_split(ft, m):
    """Amendment 2 item 5: boolean arrays (calibration, evaluation) over frames selected by m (decision groups)."""
    idx = np.where(m)[0]
    ph, tri = ft["phR"][idx], ft["tri"][idx]
    resets = np.where((np.diff(ph) < -50) & (tri[1:] == tri[:-1]))[0] + 1
    if len(resets) < 10:
        return None
    cut = resets[9]
    cal = np.zeros(len(ft["phR"]), bool); ev = np.zeros(len(ft["phR"]), bool)
    cal[idx[:cut + 1]] = True; ev[idx[cut + 1:]] = True
    return cal, ev


def overall(summ):
    return summ["ALL"][0]


# ---------------------------------------------------------------------------------------------- dev
def stage_dev():
    fts = {s: frame_table(s) for s in D.DEV}
    psi = {s: np.load(f"{OUT}/psi_{s}.npz") for s in D.DEV}
    frozen = {"cal": {}, "dev_overall": {}, "dev_overall_L": {}}
    for side in ("R", "L"):
        for name in BASE_NAMES:
            ms = {s: mask(fts[s], side, True) for s in D.DEV}
            P = np.concatenate([psi[s][name][ms[s]] for s in D.DEV])
            Y = np.concatenate([fts[s]["ph" + side][ms[s]] for s in D.DEV])
            sgn, dl = E.calibrate(P, Y)
            frozen["cal"][f"{name}|{side}"] = [int(sgn), float(dl)]
            per = []
            for s in D.DEV:
                m = mask(fts[s], side, False)
                err = E.circ_err_pct(E.apply_cal(psi[s][name][m], sgn, dl), fts[s]["ph" + side][m])
                per.append(overall(summarize(err, fts[s]["grp"][m])))
            frozen["dev_overall" if side == "R" else "dev_overall_L"][name] = [float(np.mean(per))] + [float(x) for x in per]
    ao_best = min(AO_NAMES, key=lambda k: frozen["dev_overall"][k][0])
    cands = ["PP-vel", "PP-int", ao_best]
    frozen["AO_selected"] = ao_best
    frozen["BL_star"] = min(cands, key=lambda k: frozen["dev_overall"][k][0])
    frozen["ao_clamps_dev"] = {k: int(sum(int(psi[s]["clamps"][i]) for s in D.DEV)) for i, k in enumerate(AO_NAMES)}
    frozen["theta_stats"] = theta_stats()
    frozen["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    assert not os.path.exists(f"{OUT}/frozen.json"), "frozen.json exists: never overwrite the frozen choices"
    json.dump(frozen, open(f"{OUT}/frozen.json", "w"), indent=1)
    print("AO selected", ao_best, "BL*", frozen["BL_star"])
    for k in cands:
        print(k, round(frozen["dev_overall"][k][0], 3))


# ---------------------------------------------------------------------------------------------- base (confirmation)
def stage_base():
    fr = json.load(open(f"{OUT}/frozen.json"))
    names = ["PP-vel", "PP-int", fr["AO_selected"]]
    res = {"frozen_used": {k: fr["cal"][f"{k}|R"] for k in names}, "BL_star": fr["BL_star"], "AO_selected": fr["AO_selected"],
           "est": {k: {} for k in names}, "ao_clamps_conf": {}}
    for s in D.CONF:
        ft = frame_table(s); ps = np.load(f"{OUT}/psi_{s}.npz")
        res["ao_clamps_conf"][s] = int(ps["clamps"][AO_NAMES.index(fr["AO_selected"])])
        for k in names:
            r = {}
            for side in ("R", "L"):
                sg, dl = fr["cal"][f"{k}|{side}"]
                m = mask(ft, side, False)
                err = E.circ_err_pct(E.apply_cal(ps[k][m], sg, dl), ft["ph" + side][m])
                r[side] = summarize(err, ft["grp"][m])
                if side == "R" and k.startswith("AO"):
                    m5 = m & (ft["t"] >= 300)
                    err5 = E.circ_err_pct(E.apply_cal(ps[k][m5], sg, dl), ft["phR"][m5])
                    r["R_5s"] = summarize(err5, ft["grp"][m5])
            sg, _ = fr["cal"][f"{k}|R"]
            sp = first10_split(ft, mask(ft, "R", True))
            if sp is not None:
                cal, ev = sp
                _, dl_s = E.calibrate(ps[k][cal], ft["phR"][cal], signs=(sg,))
                ev &= np.isfinite(ft["phR"])
                err = E.circ_err_pct(E.apply_cal(ps[k][ev], sg, dl_s), ft["phR"][ev])
                r["R_subjoff"] = summarize(err, ft["grp"][ev])
            res["est"][k][s] = r
        print(s, "base done", flush=True)
    json.dump(res, open(f"{OUT}/base.json", "w"), indent=1)


# ---------------------------------------------------------------------------------------------- rbm (per split)
def hidden_at(model, trials, sc, picks, batch=16):
    """hidden probabilities at frames picks[i] of every trial, through model.forward on whole standardised trials."""
    import torch
    out = [None] * len(trials)
    order = np.argsort([len(t["P"]) for t in trials])
    for b in range(0, len(order), batch):
        ids = order[b:b + batch]
        L = max(len(trials[i]["P"]) for i in ids)
        x = np.zeros((len(ids), L, trials[ids[0]]["P"].shape[1]), np.float32)
        for j, i in enumerate(ids):
            x[j, :len(trials[i]["P"])] = (trials[i]["P"] - sc.mean_) / sc.scale_
        with torch.no_grad():
            h = model.forward(torch.as_tensor(x)).numpy()
        for j, i in enumerate(ids):
            out[i] = h[j, picks[i]].astype(np.float32)
    return np.concatenate(out)


def stage_rbm(seed):
    import torch
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import cm_rep  # noqa: F401  (sets sys.path so the saved models unpickle)
    import cm_split as S
    torch.set_num_threads(2)
    f_out = f"{OUT}/rbm_s{seed}.json"
    if os.path.exists(f_out):
        return
    t0 = time.time()
    sp = S.get_split(seed, "P"); sc = sp["sc"]
    tr_subj = [S.SUBJECTS[i] for i in sp["tr_subj"]]
    subs = tr_subj + D.CONF
    trials = {s: D.subject(s) for s in subs}
    fts = {s: frame_table(s) for s in subs}
    picks = {s: [cand(t) for t in trials[s]] for s in subs}
    # features per subject at candidate frames
    feats = {}
    for name in ("canon_wp1", "w0", "canon"):
        m = torch.load(f"{HERE}/runs/P_all/{name}_s{seed}/m.pt", weights_only=False); m.eval()
        for s in subs:
            feats[(name, s)] = hidden_at(m, trials[s], sc, picks[s])
        del m
    for s in subs:
        Z = [((t["P"] - sc.mean_) / sc.scale_).astype(np.float32) for t in trials[s]]
        dZ = [np.vstack([np.zeros((1, z.shape[1]), np.float32), np.diff(z, axis=0)]) for z in Z]
        feats[("frame", s)] = np.concatenate([z[p] for z, p in zip(Z, picks[s])])
        feats[("diff", s)] = np.concatenate([d[p] for d, p in zip(dZ, picks[s])])
        th = [t["theta"] for t in trials[s]]
        feats[("hip", s)] = np.concatenate([np.c_[x, np.r_[0.0, np.diff(x)]][p] for x, p in zip(th, picks[s])])
    print("seed", seed, "features", round(time.time() - t0), "s", flush=True)

    def stack(key, side, which, decision=True):
        ms = [mask(fts[s], side, decision) for s in which]
        X = np.concatenate([feats[(key, s)][m] for s, m in zip(which, ms)]) if key != "framediff" else \
            np.concatenate([np.c_[feats[("frame", s)][m], feats[("diff", s)][m]] for s, m in zip(which, ms)])
        Y = np.concatenate([fts[s]["ph" + side][m] for s, m in zip(which, ms)])
        return X, Y

    res = {"seed": seed, "tr_subj": tr_subj, "est": {}}
    for side in ("R", "L"):
        # ---- label-free PCA-angle readouts
        for key, lab in (("canon_wp1", "RT-wp1"), ("w0", "RT-w0"), ("canon", "RT-canon"), ("frame", "PCA-frame"),
                         ("framediff", "PCA-framediff")):
            Xtr, Ytr = stack(key, side, tr_subj)
            scale = None
            if key == "framediff":
                scale = np.r_[np.ones(14), Xtr[:, 14:].std(0)]
                Xtr = Xtr / scale
            pca = PCA(2, svd_solver="full").fit(Xtr)
            ztr = pca.transform(Xtr); psi_tr = np.arctan2(ztr[:, 1], ztr[:, 0])
            sg, dl = E.calibrate(psi_tr, Ytr)
            out = {"cal": [int(sg), float(dl)], "evr": [float(x) for x in pca.explained_variance_ratio_]}
            for s in D.CONF:
                X, Y = stack(key, side, [s], decision=False)
                g = fts[s]["grp"][mask(fts[s], side, False)]
                if scale is not None:
                    X = X / scale
                z = pca.transform(X); ps = np.arctan2(z[:, 1], z[:, 0])
                r = {side: summarize(E.circ_err_pct(E.apply_cal(ps, sg, dl), Y), g)}
                if side == "R":
                    ft = fts[s]; mall = mask(ft, "R", False)
                    sp10 = first10_split(ft, mask(ft, "R", True))
                    if sp10 is not None:
                        cal, ev = sp10
                        # map frame-table booleans onto the rows of X (rows = frames with finite phR)
                        cal_r, ev_r = cal[mall], ev[mall]
                        _, dls = E.calibrate(ps[cal_r], Y[cal_r], signs=(sg,))
                        r["R_subjoff"] = summarize(E.circ_err_pct(E.apply_cal(ps[ev_r], sg, dls), Y[ev_r]), g[ev_r])
                res["est"].setdefault(lab, {}).setdefault(s, {}).update(r)
            res["est"][lab].setdefault("_fit", {})[side] = out
        # ---- oracle pair (labels used to choose the pair; reported only)
        if side == "R":
            Xtr, Ytr = stack("canon_wp1", "R", tr_subj)
            pca10 = PCA(10, svd_solver="full").fit(Xtr); ztr = pca10.transform(Xtr)
            sub = np.sort(np.random.RandomState(0).choice(len(ztr), min(10000, len(ztr)), replace=False))
            best = None
            for i in range(10):
                for j in range(i + 1, 10):
                    p = np.arctan2(ztr[sub, j], ztr[sub, i]); sg, dl = E.calibrate(p, Ytr[sub])
                    e = E.circ_err_pct(E.apply_cal(p, sg, dl), Ytr[sub]).mean()
                    if best is None or e < best[0]:
                        best = (e, i, j, sg, dl)
            _, i, j, sg, dl = best
            res["est"]["ORACLE-pair-wp1"] = {"_fit": {"R": {"pair": [i, j], "cal": [int(sg), float(dl)]}}}
            for s in D.CONF:
                X, Y = stack("canon_wp1", "R", [s], decision=False)
                g = fts[s]["grp"][mask(fts[s], "R", False)]
                z = pca10.transform(X); ps = np.arctan2(z[:, j], z[:, i])
                res["est"]["ORACLE-pair-wp1"][s] = {"R": summarize(E.circ_err_pct(E.apply_cal(ps, sg, dl), Y), g)}
        # ---- supervised references (reported only)
        for key, lab in (("hip", "SUP-hip"), ("framediff", "SUP-Pfd"), ("canon_wp1", "SUP-wp1")):
            Xtr, Ytr = stack(key, side, tr_subj)
            ss = StandardScaler().fit(Xtr)
            tgt = np.c_[np.sin(2 * np.pi * Ytr / 100), np.cos(2 * np.pi * Ytr / 100)]
            rg = Ridge(alpha=1.0).fit(ss.transform(Xtr), tgt)
            for s in D.CONF:
                X, Y = stack(key, side, [s], decision=False)
                g = fts[s]["grp"][mask(fts[s], side, False)]
                pr = rg.predict(ss.transform(X)); ps = np.arctan2(pr[:, 0], pr[:, 1])
                res["est"].setdefault(lab, {}).setdefault(s, {})[side] = summarize(E.circ_err_pct(ps, Y), g)
    json.dump(res, open(f_out + ".tmp", "w"), indent=1)
    os.replace(f_out + ".tmp", f_out)
    print("seed", seed, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    st, args = sys.argv[1], sys.argv[2:]
    if st == "psi":
        stage_psi(args or D.DEV + D.CONF)
    elif st == "dev":
        stage_dev()
    elif st == "base":
        stage_base()
    elif st == "rbm":
        for a in args:
            stage_rbm(int(a))
