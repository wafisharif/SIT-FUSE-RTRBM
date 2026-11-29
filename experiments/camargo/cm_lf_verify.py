"""Batch 21 independent verification. Re-derives key quantities through separate code paths and compares them with
the stored results. usage: python3 cm_lf_verify.py [part ...]   parts: data hidden base rbm stats order"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cm_lf_data as D

OUT = f"{HERE}/lf"
OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def circ(pred, true_pct):
    d = np.angle(np.exp(1j * (pred - 2 * np.pi * true_pct / 100)))   # independent wrap via complex angle
    return np.abs(d) / (2 * np.pi) * 100


def part_data():
    import cm_stream as ST
    import cm_h21 as H
    for subj in ("AB06", "AB15", "AB30"):
        trs = D.subject(subj)
        for tr in trs[::25]:
            ref = ST.phase60(subj, tr["trial"], len(tr["phL"]))
            check(f"phL == cm_stream.phase60 {subj} {tr['trial'][:28]}", np.array_equal(np.isnan(ref), np.isnan(tr["phL"])) and
                  np.allclose(ref[~np.isnan(ref)], tr["phL"][~np.isnan(ref)]))
        # right-leg raw table straight from the .mat file for one trial
        import convert as C
        tr = trs[3]; mode, stem = tr["trial"].split("__", 1)
        raw = "/sessions/gracious-tender-keller/mnt/Downloads/camargo"
        date = [d for d in os.listdir(f"{raw}/{subj}") if os.path.isdir(f"{raw}/{subj}/{d}")][0]
        p = np.asarray(C.load_table(f"{raw}/{subj}/{date}/{mode}/gcRight/{stem}.mat")["HeelStrike"], np.float32)
        idx = np.minimum(np.round(np.arange(len(tr["phR"])) * 10 / 3).astype(int), len(p) - 1)
        good = ~np.isnan(tr["phR"])
        check(f"phR matches raw gcRight {subj}", np.allclose(tr["phR"][good], p[idx][good]) and good.mean() > 0.5, f"valid {good.mean():.3f}")
        lab = np.load(os.path.join(D.C.NPZ, subj, tr["trial"] + ".npz"), allow_pickle=True)["label"]
        idx2 = np.minimum(np.round(np.arange(len(tr["grp"])) * 10 / 3).astype(int), len(lab) - 1)
        check(f"groups from labels {subj}", np.array_equal(tr["grp"], np.array([D.LABEL2GROUP[x] for x in lab[idx2]], np.int8)))
        cols = list(np.load(os.path.join(D.C.NPZ, subj, tr["trial"] + ".npz"), allow_pickle=True)["ik_cols"])
        check(f"theta is P column hip_flexion_r {subj}", np.allclose(tr["theta"], tr["P"][:, [c for c in cols if c not in D.S.DROP].index("hip_flexion_r")]))


def part_hidden():
    import torch
    import cm_rep  # noqa
    import cm_split as S
    import cm_stream as ST
    import cm_lf_run as R
    sp = S.get_split(3, "P"); sc = sp["sc"]
    m = torch.load(f"{HERE}/runs/P_all/canon_wp1_s3/m.pt", weights_only=False); m.eval()
    trs = D.subject("AB20")[::30]
    picks = [R.cand(t) for t in trs]
    mine = R.hidden_at(m, trs, sc, picks)
    strs = [dict(Z=((t["P"] - sc.mean_) / sc.scale_).astype(np.float32)) for t in trs]
    ref = np.concatenate(ST.padded_hidden(m, strs, batch=3, pick=picks))
    check("hidden_at == cm_stream.padded_hidden (split 3, AB20)", np.max(np.abs(mine - ref)) < 1e-6, f"max diff {np.max(np.abs(mine - ref)):.2e}")
    # frame-by-frame recurrence by hand for one short trial
    t = min(trs, key=lambda x: len(x["P"]))
    z = torch.as_tensor(((t["P"] - sc.mean_) / sc.scale_).astype(np.float32))
    h = m.h0.detach().clone(); hs = []
    with torch.no_grad():
        for k in range(len(z)):
            h, _ = m.hidden_sampling(z[k:k + 1], h.unsqueeze(0) if h.dim() == 1 else h); hs.append(h[0].numpy())
    hs = np.array(hs)[R.cand(t)]
    one = R.hidden_at(m, [t], sc, [R.cand(t)])
    check("hidden_at == manual step-by-step recurrence", np.max(np.abs(hs - one)) < 1e-5, f"max diff {np.max(np.abs(hs - one)):.2e}")


def part_base():
    """recompute the stored BL* (and the two portraits) per-subject group means for all confirmation subjects from scratch:
    phases recomputed from theta, calibration taken from frozen.json, error by an independent wrap."""
    import cm_lf_est as E
    fr = json.load(open(f"{OUT}/frozen.json")); base = json.load(open(f"{OUT}/base.json"))
    st = fr["theta_stats"]
    tw, ta = [float(x[1:]) for x in fr["AO_selected"][3:].split("_")]
    worst = 0.0
    for subj in D.CONF:
        acc = {k: {g: [] for g in range(8)} for k in ("PP-vel", "PP-int", "AO")}
        for tr in D.subject(subj):
            t = np.arange(len(tr["grp"]))
            sel = (t % 5 == 0) & (t >= 120) & (tr["grp"] >= 0) & np.isfinite(tr["phR"])
            ps = {"PP-vel": E.pp_vel(tr["theta"]), "PP-int": E.pp_int(tr["theta"]),
                  "AO": E.ao((tr["theta"] - st["mean"]) / st["sd"], tw, ta)[0]}
            for k, p in ps.items():
                kk = k if k != "AO" else fr["AO_selected"]
                s, d = fr["cal"][f"{kk}|R"]
                e = circ(s * p[sel] + d, tr["phR"][sel])
                for g in range(8):
                    acc[k][g].append(e[tr["grp"][sel] == g])
        for k in acc:
            kk = k if k != "AO" else fr["AO_selected"]
            allv = np.concatenate([np.concatenate(acc[k][g]) for g in D.DECISION])
            stored = base["est"][kk][subj]["R"]
            for g in range(8):
                v = np.concatenate(acc[k][g])
                if len(v):
                    worst = max(worst, abs(v.mean() - stored[D.GROUPS[g]][0]))
                    assert len(v) == stored[D.GROUPS[g]][2], (subj, k, g)
            worst = max(worst, abs(allv.mean() - stored["ALL"][0]))
    check("baseline per-subject group means reproduced from scratch (13 subjects x 3 estimators x 9 cells)", worst < 1e-6, f"max abs diff {worst:.2e}")
    # calibration was fit on development subjects only: refit independently on AB06-AB14 and compare
    import cm_lf_run as R
    for k in ("PP-int", fr["AO_selected"]):
        P, Y = [], []
        for subj in D.DEV:
            ft = R.frame_table(subj); ps = np.load(f"{OUT}/psi_{subj}.npz")
            m = np.isfinite(ft["phR"]) & np.isin(ft["grp"], D.DECISION)
            P.append(ps[k][m]); Y.append(ft["phR"][m])
        P, Y = np.concatenate(P), np.concatenate(Y)
        # brute-force delta on a 0.05-degree grid (independent of calibrate's two-pass search)
        best = min(((np.mean(circ(s * P[::7] + dd, Y[::7])), s, dd) for s in (1, -1) for dd in np.arange(0, 2 * np.pi, np.pi / 3600)))
        s0, d0 = fr["cal"][f"{k}|R"]
        dd = abs(np.angle(np.exp(1j * (best[2] - d0))))
        check(f"calibration {k}: sign and offset agree with brute force on development frames", best[1] == s0 and dd < np.radians(0.5), f"delta diff {np.degrees(dd):.3f} deg")


def part_rbm():
    """independent recomputation of RT-wp1 and RT-w0 label-free errors for split 5, three confirmation subjects."""
    import torch
    import cm_rep  # noqa
    import cm_split as S
    import cm_stream as ST
    from sklearn.decomposition import PCA
    stored = json.load(open(f"{OUT}/rbm_s5.json"))
    sp = S.get_split(5, "P"); sc = sp["sc"]; trs_s = [S.SUBJECTS[i] for i in sp["tr_subj"]]
    check("split 5 training subjects match stored", trs_s == stored["tr_subj"], str(trs_s))
    for name, lab in (("canon_wp1", "RT-wp1"), ("w0", "RT-w0")):
        m = torch.load(f"{HERE}/runs/P_all/{name}_s5/m.pt", weights_only=False); m.eval()

        def frames(subj, decision):
            H, Y, G = [], [], []
            trs = D.subject(subj)
            strs = [dict(Z=((t["P"] - sc.mean_) / sc.scale_).astype(np.float32)) for t in trs]
            picks = []
            for t in trs:
                tt = np.arange(len(t["grp"]))
                ok = (tt % 5 == 0) & (tt >= 120) & np.isfinite(t["phR"]) & (np.isin(t["grp"], D.DECISION) if decision else t["grp"] >= 0)
                picks.append(np.where(ok)[0])
            hh = ST.padded_hidden(m, strs, batch=8, pick=picks)
            for t, p, h in zip(trs, picks, hh):
                H.append(h); Y.append(t["phR"][p]); G.append(t["grp"][p])
            return np.concatenate(H), np.concatenate(Y), np.concatenate(G)
        tr = [frames(s, True) for s in trs_s]
        Htr = np.concatenate([x[0] for x in tr]); Ytr = np.concatenate([x[1] for x in tr])
        pca = PCA(2, svd_solver="full").fit(Htr); z = pca.transform(Htr); psi = np.arctan2(z[:, 1], z[:, 0])
        best = min(((np.mean(circ(s * psi[::5] + dd, Ytr[::5])), s, dd) for s in (1, -1) for dd in np.arange(0, 2 * np.pi, np.pi / 1800)))
        _, s0, d0 = best
        for subj in ("AB16", "AB24", "AB30"):
            H, Y, G = frames(subj, True)
            z = pca.transform(H); e = circ(s0 * np.arctan2(z[:, 1], z[:, 0]) + d0, Y)
            st = stored["est"][lab][subj]["R"]["ALL"]
            check(f"{lab} split 5 {subj}: independent overall error vs stored", abs(e.mean() - st[0]) < 0.02 and len(e) == st[2],
                  f"{e.mean():.4f} vs {st[0]:.4f}, n {len(e)} vs {st[2]}")


def part_stats():
    """recompute L1-L3 from the stored per-subject numbers with exact sign-flip enumeration (2^13) and a fresh bootstrap."""
    v = json.load(open(f"{OUT}/verdicts.json"))
    for k, t in v["tests"].items():
        d = np.array(t["per_subject"])
        signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
        p_exact = np.mean(np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12)
        rng = np.random.RandomState(12345); bm = d[rng.randint(0, len(d), (20000, len(d)))].mean(1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        same = (lo > 0) == (t["ci"][0] > 0) and (hi < 0) == (t["ci"][1] < 0)
        check(f"{k}: exact sign-flip p {p_exact:.2e} vs stored {t['p']:.2e}; CI sign agrees", same and abs(np.log10(max(p_exact, 1e-9)) - np.log10(t['p'])) < 0.3
              if p_exact < 0.01 else same and abs(p_exact - t["p"]) < 0.01, f"fresh CI [{lo:+.3f}, {hi:+.3f}]")
    # the per-subject differences are what the report says they are
    base = json.load(open(f"{OUT}/base.json")); fr = json.load(open(f"{OUT}/frozen.json"))
    bl = fr["BL_star"]
    sd_lg = np.array([base["est"][bl][s]["R"]["SD"][0] - base["est"][bl][s]["R"]["LG"][0] for s in D.CONF])
    check("L1a per-subject differences match base.json", np.allclose(sd_lg, v["tests"]["L1a: BL* SD - LG"]["per_subject"]))
    rbm = [json.load(open(f"{OUT}/rbm_s{s}.json")) for s in range(1, 11)]
    w0 = np.array([np.mean([r["est"]["RT-w0"][s]["R"]["ALL"][0] for r in rbm]) for s in D.CONF])
    wp = np.array([np.mean([r["est"]["RT-wp1"][s]["R"]["ALL"][0] for r in rbm]) for s in D.CONF])
    check("L2 per-subject differences match rbm files", np.allclose(w0 - wp, v["tests"]["L2: RT-w0 - RT-wp1"]["per_subject"]))
    blv = np.array([base["est"][bl][s]["R"]["ALL"][0] for s in D.CONF])
    check("L3 per-subject differences match", np.allclose(blv - wp, v["tests"]["L3: BL* - RT-wp1"]["per_subject"]))


def part_order():
    """frozen.json was written before any confirmation result file."""
    t_fr = os.path.getmtime(f"{OUT}/frozen.json")
    later = [f for f in ["base.json"] + [f"rbm_s{s}.json" for s in range(1, 11)] if os.path.getmtime(f"{OUT}/{f}") > t_fr]
    check("frozen.json predates base.json and all rbm files", len(later) == 11, f"{len(later)}/11 later")
    import inspect
    import cm_lf_run as R
    src = inspect.getsource(R.stage_dev)
    check("stage_dev reads development subjects only", "D.CONF" not in src)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["data", "hidden", "base", "rbm", "stats", "order"]
    for p in parts:
        globals()["part_" + p]()
    print(f"{sum(OK)}/{len(OK)} checks passed")
