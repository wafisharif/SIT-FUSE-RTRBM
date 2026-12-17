"""Batch 31 stair-descent diagnosis (descriptive, not registered). Why are the RBM encoders worse than LIN at stair descent (SD)
on the Camargo confirmation subjects? For each estimator the batch 31 fit is recreated exactly (checked against the stored
per-frame errors), then the SD (and, for contrast, LG) error is split into:
  bias      circular mean of the signed error per subject (a constant phase offset at that condition)
  debiased  mean |error| after removing each subject's own SD bias (what an oracle per-condition offset would leave)
  raw       mean |error| of the calibrated plane phase before the PLL (does tracking help or hurt?)
  radius    median projection radius / training median (weak rotation in the plane?)
  slips     share of SD strides whose tracked phase advances by < 0.75 or > 1.25 cycles
usage: python3 cm31_diag.py -> k31/diag_sd.json, k31/diag_sd.txt"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cm_lf_data as D
import cm_lf_est as E
import cm_lf_run as LR
import cm31
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator, apply_calibration, wrap

TWO_PI = 2 * np.pi
SD, LG = D.GROUPS.index("SD"), D.GROUPS.index("LG")


def fit(enc, seed):
    sc, _ = cm31.scaler(enc)
    m = None if enc == "LIN" else torch.load(f"{cm31.model_dir(enc, seed)}/m.pt", weights_only=False).eval()
    Xs, Xp, Zc = [], [], []
    for s in D.DEV:
        F, Zs = cm31.subject_feats(enc, s, sc, m)
        for tr, f, z in zip(D.subject(s), F, Zs):
            c = D.scored(tr, "R", D.DECISION)
            if len(c):
                Xs.append(f[c]); Xp.append(f[c - 1]); Zc.append(z[c][:, :cm31.NC])
    Xs, Xp, Zc = (np.concatenate(a).astype(np.float64) for a in (Xs, Xp, Zc))
    est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0), select="harmonic")
    nF = Xs.shape[1] // 2
    if enc == "LIN":
        est.fit(Xs, Xp, scale=np.r_[np.ones(nF), Xs[:, nF:].std(0)], Z=Xs[:, :nF])
    else:
        est.fit(Xs, Xp, Z=Zc)
    P_, Y_ = [], []
    for s in D.DEV:
        F, _ = cm31.subject_feats(enc, s, sc, m)
        for tr, f in zip(D.subject(s), F):
            c = D.scored(tr, "R", D.DECISION)
            if len(c):
                P_.append(est.track(*est.raw_phase(f.astype(np.float64)))[c]); Y_.append(tr["phR"][c])
    est.calibrate(np.concatenate(P_), np.concatenate(Y_))
    return est, sc, m


def subject_diag(est, sc, m, enc, s):
    F, _ = cm31.subject_feats(enc, s, sc, m)
    rows = {k: [] for k in ("trk", "raw", "rad", "true", "grp", "tri", "t")}
    slips = {SD: [], LG: []}
    for i, (tr, f) in enumerate(zip(D.subject(s), F)):
        psi, r = est.raw_phase(f.astype(np.float64))
        trk = apply_calibration(est.track(psi, r), est.sign, est.offset)
        raw = apply_calibration(psi, est.sign, est.offset)
        c = LR.cand(tr); ok = np.isfinite(tr["phR"][c]); c = c[ok]
        for k, v in (("trk", trk[c]), ("raw", raw[c]), ("rad", r[c]), ("true", tr["phR"][c]), ("grp", tr["grp"][c]),
                     ("tri", np.full(len(c), i)), ("t", c)):
            rows[k].append(v)
        # phase advance over each labelled stride of SD / LG (all frames, unwrapped)
        ph = tr["phR"]; fin = np.isfinite(ph)
        starts = np.where(fin & np.r_[True, ~fin[:-1] | (np.diff(np.nan_to_num(ph)) < 0)])[0]
        for a in starts:
            b = a
            while b + 1 < len(ph) and fin[b + 1] and ph[b + 1] >= ph[b]:
                b += 1
            if b - a < 20 or ph[a] > 5 or ph[b] < 95:
                continue                       # complete strides only
            g = np.bincount(tr["grp"][a:b + 1][tr["grp"][a:b + 1] >= 0], minlength=8).argmax()
            if g in slips:
                adv = np.sum(wrap(np.diff(trk[a:b + 1]))) / TWO_PI
                slips[g].append(adv)
    out = {k: np.concatenate(v) for k, v in rows.items()}
    return out, slips


def main():
    res = {}
    ests = [("LIN", None)] + [(e, s) for e in ("DE10", "X", "DE0") for s in (0, 1, 2)]
    for enc, seed in ests:
        est, sc, m = fit(enc, seed)
        stored = json.load(open(f"{cm31.OUT}/eval_{'LIN' if enc == 'LIN' else f'{enc}_s{seed}'}.json"))
        per = {}
        for s in D.CONF:
            d, slips = subject_diag(est, sc, m, enc, s)
            e_trk = E.circ_err_pct(d["trk"], d["true"]); e_raw = E.circ_err_pct(d["raw"], d["true"])
            signed = wrap(d["trk"] - TWO_PI * d["true"] / 100.0)
            assert abs(e_trk[np.isin(d["grp"], D.DECISION)].mean() - stored["est"][s]["R"]["ALL"][0]) < 1e-6, (enc, seed, s)
            r = {}
            for gname, g in (("SD", SD), ("LG", LG)):
                k = d["grp"] == g
                if not k.any():
                    continue
                bias = float(np.angle(np.exp(1j * signed[k]).mean()))
                r[gname] = dict(err=float(e_trk[k].mean()), bias_pct=100 * bias / TWO_PI,
                                debiased=float((np.abs(wrap(signed[k] - bias)) / TWO_PI * 100).mean()),
                                raw=float(e_raw[k].mean()), radius=float(np.median(d["rad"][k])),
                                slip=float(np.mean([(a < 0.75) or (a > 1.25) for a in slips[g]])) if slips[g] else None,
                                n_strides=len(slips[g]))
            per[s] = r
        res[f"{enc}{'' if seed is None else f'_s{seed}'}"] = per
        print(enc, seed, "done", flush=True)
    json.dump(res, open(f"{cm31.OUT}/diag_sd.json", "w"), indent=1)
    # summary (mean over subjects; RBM encoders also averaged over seeds)
    L = ["Stair-descent diagnosis (Camargo confirmation subjects; descriptive)",
         f"  {'estimator':8s} {'cond':4s} {'error':>7s} {'|bias|':>7s} {'debiased':>9s} {'raw (no PLL)':>13s} {'radius':>7s} {'slip share':>11s}"]
    summ = {}
    for enc in ("LIN", "DE10", "X", "DE0"):
        keys = [k for k in res if k == enc or k.startswith(enc + "_s")]
        for gname in ("SD", "LG"):
            f = lambda q: np.mean([np.mean([res[k][s][gname][q] for s in D.CONF if gname in res[k][s] and res[k][s][gname][q] is not None]) for k in keys])
            fb = np.mean([np.mean([abs(res[k][s][gname]["bias_pct"]) for s in D.CONF if gname in res[k][s]]) for k in keys])
            summ[(enc, gname)] = dict(err=f("err"), absbias=fb, debiased=f("debiased"), raw=f("raw"), radius=f("radius"), slip=f("slip"))
            v = summ[(enc, gname)]
            L.append(f"  {enc:8s} {gname:4s} {v['err']:7.2f} {v['absbias']:7.2f} {v['debiased']:9.2f} {v['raw']:13.2f} {v['radius']:7.2f} {v['slip']:11.3f}")
    sb = {enc: [np.mean([res[k][s]['SD']['bias_pct'] for k in res if k == enc or k.startswith(enc + '_s')]) for s in D.CONF] for enc in ("LIN", "DE10", "X")}
    L += ["", "  signed SD bias per subject (% of cycle; + = estimate ahead of truth):"]
    for enc, v in sb.items():
        L.append(f"    {enc:5s} " + " ".join(f"{x:+5.1f}" for x in v) + f"   mean {np.mean(v):+.2f}")
    txt = "\n".join(L)
    open(f"{cm31.OUT}/diag_sd.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    torch.set_num_threads(2)
    os.environ["TQDM_DISABLE"] = "1"
    main()
