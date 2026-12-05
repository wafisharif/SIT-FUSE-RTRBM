"""PREREGISTRATION_29 report: F1-F5 (Holm over 5; exact sign-flip 2^10, bootstrap 10,000 seed 0; supported = Holm p < .05 and
CI on the predicted side) plus the reported tables. -> gg/p29_report.txt, gg/p29_verdicts.json, gg/p29_ladderA.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
from gg27_report import slope, stride_index, family, fmt_tests, table, test

OUT = f"{HERE}/gg"
LEVELS = ["J12", "J2", "C2", "C1v", "J1v"]
LABS = ["X", "X-w0", "W0T", "DE", "LIN"]
NCH = {"J12": 12, "J2": 2, "C2": 2, "C1v": 2, "J1v": 2}
XDIR = {"J12": "models", "J2": "models_27/J2", "C2": "models_27/C2", "C1v": "models_28/C1v", "J1v": "models_28/J1v"}


def per_subject(level):
    per = {}
    for f in range(1, 6):
        e = json.load(open(f"{OUT}/p29_{level}_f{f}.json"))
        for lab, v in e["est"].items():
            for s in e["test"]:
                per.setdefault(lab, {})[s] = v[s]["R"]
    return per


def val(per, lab, g="ALL"):
    return np.array([per[lab][s][g][0] if per[lab][s][g][0] is not None else np.nan for s in G.SUBJ], float)


def ladder_A():
    res = {}
    for f in range(1, 6):
        e = json.load(open(f"{OUT}/p29_J12_f{f}.json")); z = np.load(f"{OUT}/p29_J12_f{f}.npz")
        for s in e["test"]:
            trials = G.subject(s)
            tri, frm, grp = z[f"{s}|trial"], z[f"{s}|frame"], z[f"{s}|grp"]
            sidx = np.full(len(tri), np.nan); skey = np.full(len(tri), -1, np.int64)
            for k in np.unique(tri):
                fr, sid = stride_index(trials[k]["phR"]); m = tri == k
                sidx[m] = fr[frm[m]]; skey[m] = k * 100000 + sid[frm[m]]
            ok = np.isin(grp, G.DECISION) & np.isfinite(sidx)
            u, first = np.unique(skey[ok], return_index=True)
            q1, q2 = np.quantile(sidx[ok][first], [1 / 3, 2 / 3])
            lev = np.where(sidx <= q1, 0, np.where(sidx <= q2, 1, 2))
            res[s] = {lab: [float(z[f"{lab}|{s}|err"][ok & (lev == j)].mean()) for j in range(3)] for lab in e["est"]}
            res[s]["n_strides"] = int(len(u))
    return res


def explained(level, ctrl):
    out = []
    for f in range(1, 6):
        if ctrl in ("canon_wp1", "w0"):
            d = json.load(open(f"{OUT}/{XDIR[level]}/{ctrl}_f{f}/done.json")); out.append(1 - d["train_mse_final"] / (30 * NCH[level]))
        else:
            out.append(json.load(open(f"{OUT}/models_29/{level}/{ctrl}_f{f}/done.json"))["explained"])
    return out


def main():
    P = {lv: per_subject(lv) for lv in LEVELS}
    A = ladder_A()
    DA = lambda lab: np.array([[A[s][lab][j] - A[s]["X"][j] for j in range(3)] for s in G.SUBJ])
    thin_de = np.mean([val(P[lv], "DE") - val(P[lv], "X") for lv in ("J2", "C2", "C1v", "J1v")], 0)
    thin_w0t = np.mean([val(P[lv], "W0T") - val(P[lv], "X") for lv in ("J2", "C2")], 0)
    T = {}
    test("F1: W0T - X at J12", val(P["J12"], "W0T") - val(P["J12"], "X"), T)
    test("F2: DE - X at J12", val(P["J12"], "DE") - val(P["J12"], "X"), T)
    test("F3: slope of (W0T - X) over stride non-stationarity tertiles, J12", slope(DA("W0T")), T)
    test("F4: DE - X, mean over J2, C2, C1v, J1v", thin_de, T)
    test("F5: W0T - X, mean over J2, C2", thin_w0t, T)
    family(T)
    rep = ["=== PREREGISTRATION_29: fair non-recurrent controls (Holm over 5) ===", *fmt_tests(T), ""]
    rep += table([(lab, [np.mean(val(P[lv], lab)) for lv in LEVELS]) for lab in LABS]
                 + [(f"{lab} - X", [np.mean(val(P[lv], lab) - val(P[lv], "X")) for lv in LEVELS]) for lab in ("X-w0", "W0T", "DE", "LIN")],
                 LEVELS, "  mean error by level (% of cycle, overall)")
    rep += ["  participants with X better than the control, per level: "
            + "; ".join(f"{lv}: " + ", ".join(f"{lab} {int((val(P[lv], lab) > val(P[lv], 'X')).sum())}/10" for lab in ("X-w0", "W0T", "DE")) for lv in LEVELS)]
    for lv in LEVELS:
        rep += table([(lab, [np.nanmean(val(P[lv], lab, g)) for g in G.GROUPS[:6]]) for lab in LABS], G.GROUPS[:6], f"  {lv} by group")
    rep += ["", "  Ladder A on J12 (mean error by stride non-stationarity tertile)"]
    rep += table([(lab, [np.mean([A[s][lab][j] for s in G.SUBJ]) for j in range(3)]) for lab in LABS], ["low", "mid", "high"], "")
    for lab in ("X-w0", "W0T", "DE"):
        sl = slope(DA(lab)); rep.append(f"  (reported) slope of ({lab} - X): {sl.mean():+.3f}; high-tertile gap {DA(lab)[:, 2].mean():+.3f}")
    rep += ["", "  reconstruction: fraction of training windows explained (mean over folds) [min, max]"]
    tr = {}
    for lv in LEVELS:
        row = []
        for lab, ctrl in (("X", "canon_wp1"), ("X-w0", "w0"), ("W0T", "W0T"), ("DE", "DE")):
            e = explained(lv, ctrl); tr.setdefault(lv, {})[lab] = e
            row.append(f"{lab} {np.mean(e):.3f} [{min(e):.3f}, {max(e):.3f}]")
        rep.append(f"    {lv:4s}  " + "   ".join(row))
    txt = "\n".join(rep)
    open(f"{OUT}/p29_report.txt", "w").write(txt)
    json.dump({"F": T, "levels": {lv: {lab: float(np.mean(val(P[lv], lab))) for lab in LABS} for lv in LEVELS}, "explained": tr},
              open(f"{OUT}/p29_verdicts.json", "w"), indent=1)
    json.dump(A, open(f"{OUT}/p29_ladderA.json", "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
