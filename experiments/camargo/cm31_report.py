"""PREREGISTRATION_31 report: K1-K5 on the Camargo confirmation subjects (13). Sign-flip 100,000 random flips (seed 1),
bootstrap 10,000 (seed 0), Holm over 5; supported = Holm p < .05 and CI on the predicted side. -> k31/report.txt, k31/verdicts.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, f"{REPO}/experiments/gregg")
import cm_lf_data as D
from cm_lf_report import boot_ci, holm, signflip_p

OUT = f"{HERE}/k31"
ENCS = ["X", "DE0", "DE10", "DE20"]
SEEDS = [0, 1, 2]
GROUPS = ["LG", "RA", "RD", "SA", "SD", "TR", "ALL"]


def load():
    E = {enc: [json.load(open(f"{OUT}/eval_{enc}_s{s}.json")) for s in SEEDS] for enc in ENCS}
    E["LIN"] = [json.load(open(f"{OUT}/eval_LIN.json"))]
    return E


def err(E, enc, g="ALL", stat=0):
    """per confirmation subject, mean over seeds."""
    return np.array([np.mean([r["est"][s]["R"][g][stat] for r in E[enc]]) for s in D.CONF])


def tertiles(enc):
    from gg27_report import stride_index
    out = {}
    for s in D.CONF:
        trials = D.subject(s); vals = []
        for sd in (SEEDS if enc != "LIN" else [None]):
            z = np.load(f"{OUT}/eval_{enc}_s{sd}.npz" if sd is not None else f"{OUT}/eval_LIN.npz")
            tri, frm, grp, e = z[f"{s}|trial"], z[f"{s}|frame"], z[f"{s}|grp"], z[f"{s}|err"]
            sidx = np.full(len(tri), np.nan); skey = np.full(len(tri), -1, np.int64)
            for k in np.unique(tri):
                fr, sid = stride_index(trials[k]["phR"]); mk = tri == k
                sidx[mk] = fr[frm[mk]]; skey[mk] = k * 100000 + sid[frm[mk]]
            ok = np.isin(grp, D.DECISION) & np.isfinite(sidx)
            _, first = np.unique(skey[ok], return_index=True)
            q1, q2 = np.quantile(sidx[ok][first], [1 / 3, 2 / 3])
            lev = np.where(sidx <= q1, 0, np.where(sidx <= q2, 1, 2))
            vals.append([float(e[ok & (lev == j)].mean()) for j in range(3)])
        out[s] = np.mean(vals, 0).tolist()
    return out


def main():
    E = load()
    base = json.load(open(f"{HERE}/lf/base.json")); ao = base["AO_selected"]; assert ao == "AO_w4.0_a2.0"
    AO = lambda g="ALL": np.array([base["est"][ao][s]["R"][g][0] for s in D.CONF])
    PP = lambda g="ALL": np.array([base["est"]["PP-vel"][s]["R"][g][0] for s in D.CONF])
    runs22 = [json.load(open(f"{HERE}/ph22/conf_s{s}.json")) for s in range(1, 11)]
    X22 = lambda g="ALL": np.array([np.mean([r["est"]["X"][s]["R"][g][0] for r in runs22]) for s in D.CONF])
    T = {}
    for name, d in (("K1: AO-hip - DE-10 overall", AO() - err(E, "DE10")),
                    ("K2: DE-0 - DE-10 overall (history helps)", err(E, "DE0") - err(E, "DE10")),
                    ("K3: DE-0 - X overall (recurrent memory beats none)", err(E, "DE0") - err(E, "X")),
                    ("K4: X - DE-10 + 0.5 (DE-10 non-inferior to X, margin 0.5)", err(E, "X") - err(E, "DE10") + 0.5),
                    ("K5: LIN - DE-10 overall", err(E, "LIN") - err(E, "DE10"))):
        lo, hi = boot_ci(d)
        T[name] = dict(mean=float(d.mean()), ci=[lo, hi], p=signflip_p(d), per_subject=d.tolist(), pos=int((d > 0).sum()))
    for (n, t), a in zip(T.items(), holm([t["p"] for t in T.values()])):
        t["holm"] = float(a); t["supported"] = bool(a < 0.05 and t["ci"][0] > 0)
    rep = ["=== PREREGISTRATION_31: Camargo confirmation subjects AB15-AB30 (13), Holm over 5 ===",
           *[f"  {n:58s} {t['mean']:+7.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]  p {t['p']:.5f}  Holm {t['holm']:.5f}  "
             f"{t['pos']}/13  {'SUPPORTED' if t['supported'] else 'not supported'}" for n, t in T.items()], "",
           "  mean error by group (% of cycle, right leg; RBM encoders averaged over 3 seeds)",
           "  " + f"{'':22s}" + "".join(f"{g:>8s}" for g in GROUPS)]
    rows = [("X (RTRBM)", lambda g: err(E, "X", g)), ("DE-0 (no history)", lambda g: err(E, "DE0", g)),
            ("DE-10 (167 ms)", lambda g: err(E, "DE10", g)), ("DE-20 (333 ms)", lambda g: err(E, "DE20", g)),
            ("LIN (no encoder)", lambda g: err(E, "LIN", g)), ("AO-hip", AO), ("PP-vel", PP), ("X batch 22 (ref)", X22)]
    for lab, fn in rows:
        rep.append("  " + f"{lab:22s}" + "".join(f"{np.nanmean(fn(g)):8.2f}" for g in GROUPS))
    rep += ["", "  (reported) DE-20 - DE-10 overall: "
            + (lambda d: f"{d.mean():+.3f} [{boot_ci(d)[0]:+.3f}, {boot_ci(d)[1]:+.3f}], DE-20 better in {int((d < 0).sum())}/13")(err(E, "DE20") - err(E, "DE10")),
            "  (reported) X - DE-10 overall (no margin): "
            + (lambda d: f"{d.mean():+.3f} [{boot_ci(d)[0]:+.3f}, {boot_ci(d)[1]:+.3f}], DE-10 better in {int((d > 0).sum())}/13")(err(E, "X") - err(E, "DE10")),
            "  seed spread (overall mean per seed): " + "; ".join(f"{enc} " + ", ".join(f"{np.mean([E[enc][i]['est'][s]['R']['ALL'][0] for s in D.CONF]):.2f}" for i in range(3)) for enc in ENCS)]
    rep += ["", "  mean error by stride steadiness tertile (steady, mid, unsteady)"]
    TT = {}
    for enc in ENCS + ["LIN"]:
        t = tertiles(enc); TT[enc] = t
        rep.append(f"    {enc:5s} " + "  ".join(f"{np.mean([t[s][j] for s in D.CONF]):.2f}" for j in range(3)))
    g0 = np.array([[TT["DE0"][s][j] - TT["DE10"][s][j] for j in range(3)] for s in D.CONF])
    gx = np.array([[TT["DE0"][s][j] - TT["X"][s][j] for j in range(3)] for s in D.CONF])
    rep += [f"    history gain DE-0 - DE-10 by tertile: " + ", ".join(f"{v:+.2f}" for v in g0.mean(0)) + f"  (unsteady minus steady {np.mean(g0[:, 2] - g0[:, 0]):+.2f}, larger in {int((g0[:, 2] > g0[:, 0]).sum())}/13)",
            f"    memory gain DE-0 - X by tertile:      " + ", ".join(f"{v:+.2f}" for v in gx.mean(0)) + f"  (unsteady minus steady {np.mean(gx[:, 2] - gx[:, 0]):+.2f}, larger in {int((gx[:, 2] > gx[:, 0]).sum())}/13)"]
    rep += ["", "  reconstruction (fraction of training windows explained, per seed):"]
    for enc in ENCS:
        rep.append(f"    {enc:5s} " + ", ".join(f"{json.load(open(f'{OUT}/models/{enc}_s{s}/done.json'))['explained']:.3f}" for s in SEEDS)
                   + f"   |W'|max " + ", ".join(f"{json.load(open(f'{OUT}/models/{enc}_s{s}/done.json'))['wprime_absmax']:.2f}" for s in SEEDS))
    txt = "\n".join(rep)
    open(f"{OUT}/report.txt", "w").write(txt)
    json.dump({"K": T, "tertiles": TT}, open(f"{OUT}/verdicts.json", "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
