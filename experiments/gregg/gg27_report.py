"""PREREGISTRATION_27 report: Ladders C, J, A, B. Exact two-sided sign-flip over 2^10, bootstrap CI (10,000, seed 0),
Holm within each family at alpha .05; supported only if Holm p < .05 and the CI lies on the predicted (positive) side.
-> gg/p27_report.txt, gg/p27_verdicts.json, gg/p27_ladderA.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
from gg_report import boot, exact_p, holm

OUT = f"{HERE}/gg"
DEC = G.DECISION
LADDER = {"C": ["C7", "C4", "C2", "C1"], "J": ["J12", "J7", "J2", "J1"]}
SEVS = ["S0", "S1", "S2", "S3"]


def per_subject(level, sev="S0"):
    """{estimator: {subj: summary}} merged over the five folds."""
    per = {}
    for f in range(1, 6):
        e = json.load(open(f"{OUT}/p27_{level}_{sev}_f{f}.json"))
        for lab, v in e["est"].items():
            for s in e["test"]:
                per.setdefault(lab, {})[s] = v[s]["R"]
    return per


def val(per, lab, g="ALL"):
    return np.array([per[lab][s][g][0] if per[lab][s][g][0] is not None else np.nan for s in G.SUBJ], float)


def slope(D):
    """D: (participants, levels) -> per-participant least-squares slope over level index 0..L-1."""
    x = np.arange(D.shape[1], dtype=float); x -= x.mean()
    return (D - D.mean(1, keepdims=True)) @ x / (x @ x)


# ------------------------------------------------------------------------------------------- Ladder A strides
def strides(ph):
    """stride id per frame (-1 where no phase), and per stride (start time, duration) from the linear phase labels."""
    n = len(ph); t = np.arange(n) / 60.0; sid = np.full(n, -1); info = []
    cur = -1; prev_ok = False
    for i in range(n):
        if not np.isfinite(ph[i]):
            prev_ok = False; continue
        if not prev_ok or ph[i] < ph[i - 1]:
            cur += 1; info.append([i, i])
        sid[i] = cur; info[cur][1] = i; prev_ok = True
    out = []
    for a, b in info:
        if b == a:
            out.append((np.nan, np.nan)); continue
        sl = (ph[b] - ph[a]) / (t[b] - t[a])
        out.append((t[a] - ph[a] / sl, 100.0 / sl))
    return sid, out


def stride_index(ph):
    """per-frame non-stationarity |ln(T_k / T_{k-1})| (NaN without a contiguous predecessor) and per-frame stride key."""
    sid, info = strides(ph)
    s_of = np.full(len(info), np.nan)
    for k in range(1, len(info)):
        ta, T = info[k]; tp, Tp = info[k - 1]
        if np.isfinite(T) and np.isfinite(Tp) and abs(tp + Tp - ta) < 0.5 / 60.0:
            s_of[k] = abs(np.log(T / Tp))
    fr = np.where(sid >= 0, s_of[np.maximum(sid, 0)], np.nan)
    return fr, sid


def ladder_A(level, subject_fn):
    """per participant: Delta (X-w0 - X), and every estimator's mean error, in tertiles of stride non-stationarity."""
    res = {}
    for f in range(1, 6):
        e = json.load(open(f"{OUT}/p27_{level}_S0_f{f}.json")); z = np.load(f"{OUT}/p27_{level}_S0_f{f}.npz")
        labs = [k for k in e["est"]]
        for s in e["test"]:
            trials = subject_fn(s)
            tri, frm, grp = z[f"{s}|trial"], z[f"{s}|frame"], z[f"{s}|grp"]
            sidx = np.full(len(tri), np.nan); skey = np.full(len(tri), -1, np.int64)
            for k in np.unique(tri):
                fr, sid = stride_index(trials[k]["phR"]); m = tri == k
                sidx[m] = fr[frm[m]]; skey[m] = k * 100000 + sid[frm[m]]
            ok = np.isin(grp, DEC) & np.isfinite(sidx)
            u, first = np.unique(skey[ok], return_index=True)
            q1, q2 = np.quantile(sidx[ok][first], [1 / 3, 2 / 3])
            lev = np.where(sidx <= q1, 0, np.where(sidx <= q2, 1, 2))
            r = {"q": [float(q1), float(q2)], "n_strides": int(len(u)), "n_frames": [int((ok & (lev == j)).sum()) for j in range(3)],
                 "mean_index": [float(np.mean(sidx[ok][first][lev[ok][first] == j])) for j in range(3)]}
            for lab in labs:
                err = z[f"{lab}|{s}|err"]
                r[lab] = [float(err[ok & (lev == j)].mean()) for j in range(3)]
            res[s] = r
    return res


def test(name, d, report):
    lo, hi = boot(d)
    report[name] = dict(mean=float(d.mean()), ci=[lo, hi], p=exact_p(d), per_subject=d.tolist(), pos=int((d > 0).sum()))


def family(tests):
    adj = holm([t["p"] for t in tests.values()])
    for (n, t), a in zip(tests.items(), adj):
        t["holm"] = float(a); t["supported"] = bool(a < 0.05 and t["ci"][0] > 0)
    return tests


def fmt_tests(tests):
    out = []
    for n, t in tests.items():
        out.append(f"  {n:58s} {t['mean']:+7.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]  p {t['p']:.4f}  Holm {t['holm']:.4f}  "
                   f"{t['pos']}/10  {'SUPPORTED' if t['supported'] else 'not supported'}")
    return out


def table(rows, cols, title):
    out = [title, "  " + f"{'':14s}" + "".join(f"{c:>9s}" for c in cols)]
    for lab, v in rows:
        out.append("  " + f"{lab:14s}" + "".join(f"{x:9.2f}" if np.isfinite(x) else f"{'-':>9s}" for x in v))
    return out


def main():
    rep, V = [], {}
    # ---------------------------------------------------------------- Ladders C and J
    for fam, levels in LADDER.items():
        P = {lv: per_subject(lv) for lv in levels}
        D = np.stack([val(P[lv], "X-w0") - val(P[lv], "X") for lv in levels], 1)
        top, bot = levels[0], levels[-1]
        ao = "AO-thigh" if fam == "C" else "AO-hip"
        T = {}
        test(f"{fam}1: slope of (X-w0 - X) over {'..'.join(levels)}", slope(D), T)
        test(f"{fam}2: X-w0 - X at {bot}", D[:, -1], T)
        if fam == "C":
            test(f"C3: {ao} - X at {bot}", val(P[bot], ao) - val(P[bot], "X"), T)
            test(f"C4: LIN - X at {bot} (thigh phase portrait)", val(P[bot], "LIN") - val(P[bot], "X"), T)
        V[fam] = family(T)
        labs = ["X", "X-w0", "LIN", ao, "AO-fused"]
        rep += [f"=== Ladder {fam} ===", *fmt_tests(T)]
        rep += table([(lab, [np.nanmean(val(P[lv], lab)) if lab in P[lv] else np.nan for lv in levels]) for lab in labs]
                     + [("X-w0 - X", list(D.mean(0))), ("LIN - X", [np.mean(val(P[lv], "LIN") - val(P[lv], "X")) for lv in levels])],
                     levels, "  mean error by level (% of cycle, overall)")
        for lv in levels:
            rep += table([(lab, [np.nanmean(val(P[lv], lab, g)) for g in G.GROUPS[:6]]) for lab in labs if lab in P[lv]],
                         G.GROUPS[:6], f"  {lv} by group")
        rep += ["  participants with X-w0 > X per level: " + ", ".join(f"{lv} {int((D[:, i] > 0).sum())}/10" for i, lv in enumerate(levels)), ""]
        V[fam + "_levels"] = {lv: {lab: float(np.nanmean(val(P[lv], lab))) for lab in P[lv]} for lv in levels}
        V[fam + "_delta"] = D.tolist()
    # ---------------------------------------------------------------- Ladder A (J12, registered) and C7 (reported)
    A = ladder_A("J12", G.subject)
    D = np.array([[A[s]["X-w0"][j] - A[s]["X"][j] for j in range(3)] for s in G.SUBJ])
    T = {}
    test("A1: slope of (X-w0 - X) over stride non-stationarity tertiles", slope(D), T)
    test("A2: X-w0 - X in the high tertile", D[:, 2], T)
    V["A"] = family(T)
    rep += ["=== Ladder A (joint angles, J12) ===", *fmt_tests(T)]
    rep += table([(lab, [np.mean([A[s][lab][j] for s in G.SUBJ]) for j in range(3)]) for lab in ("X", "X-w0", "LIN", "AO-hip", "AO-fused")]
                 + [("X-w0 - X", list(D.mean(0)))], ["low", "mid", "high"], "  mean error by tertile")
    rep += ["  mean |ln(T_k/T_k-1)| per tertile: " + ", ".join(f"{np.mean([A[s]['mean_index'][j] for s in G.SUBJ]):.4f}" for j in range(3)),
            "  strides per participant: " + ", ".join(str(A[s]["n_strides"]) for s in G.SUBJ), ""]
    A7 = ladder_A("C7", G.subject_seg)
    D7 = np.array([[A7[s]["X-w0"][j] - A7[s]["X"][j] for j in range(3)] for s in G.SUBJ])
    rep += table([(lab, [np.mean([A7[s][lab][j] for s in G.SUBJ]) for j in range(3)]) for lab in ("X", "X-w0", "LIN", "AO-thigh", "AO-fused")]
                 + [("X-w0 - X", list(D7.mean(0)))], ["low", "mid", "high"], "  (reported) Ladder A on segment inclinations, C7")
    rep += [f"  (reported) C7 slope {slope(D7).mean():+.3f}, sign-flip p {exact_p(slope(D7)):.4f}", ""]
    json.dump({"J12": A, "C7": A7}, open(f"{OUT}/p27_ladderA.json", "w"), indent=1)
    # ---------------------------------------------------------------- Ladder B
    PB = {sv: per_subject("C7", sv) for sv in SEVS}
    D = np.stack([val(PB[sv], "X-w0") - val(PB[sv], "X") for sv in SEVS], 1)
    T = {}
    test("B1: slope of (X-w0 - X) over S0..S3", slope(D), T)
    test("B2: AO-thigh - X at S2", val(PB["S2"], "AO-thigh") - val(PB["S2"], "X"), T)
    test("B3: LIN - X at S2", val(PB["S2"], "LIN") - val(PB["S2"], "X"), T)
    V["B"] = family(T)
    labs = ["X", "X-w0", "LIN", "AO-thigh", "AO-fused"]
    rep += ["=== Ladder B (simulated sensor error, C7) ===", *fmt_tests(T)]
    rep += table([(lab, [np.mean(val(PB[sv], lab)) for sv in SEVS]) for lab in labs] + [("X-w0 - X", list(D.mean(0)))], SEVS,
                 "  mean error by severity")
    rep += table([(lab, [np.mean(val(PB["S2"], lab, g)) for g in G.GROUPS[:6]]) for lab in labs], G.GROUPS[:6], "  S2 by group")
    V["B_levels"] = {sv: {lab: float(np.mean(val(PB[sv], lab))) for lab in labs} for sv in SEVS}
    if all(os.path.exists(f"{OUT}/p27_C1_S2_f{f}.json") for f in range(1, 6)):
        P = per_subject("C1", "S2")
        rep += table([(lab, [np.mean(val(P, lab))]) for lab in ("X", "X-w0", "LIN", "AO-thigh")], ["C1/S2"], "  (reported) single thigh under S2")
        V["C1_S2"] = {lab: float(np.mean(val(P, lab))) for lab in ("X", "X-w0", "LIN", "AO-thigh")}
    # ---------------------------------------------------------------- training summaries
    rep += ["", "=== training (final MSE, max |W'|; mean over folds) ==="]
    for lv in LADDER["C"][1:] + LADDER["J"][1:]:
        for m in ("canon_wp1", "w0"):
            d = [json.load(open(f"{OUT}/models_27/{lv}/{m}_f{f}/done.json")) for f in range(1, 6)]
            div = sum(bool(x.get("diverged")) for x in d)
            rep.append(f"  {lv:4s} {m:10s} mse {np.mean([x['train_mse_final'] for x in d if not x.get('diverged')]):8.3f}  "
                       f"|W'|max {np.mean([x['wprime_absmax'] for x in d if not x.get('diverged')]):6.3f}  diverged {div}")
    txt = "\n".join(rep)
    open(f"{OUT}/p27_report.txt", "w").write(txt)
    json.dump(V, open(f"{OUT}/p27_verdicts.json", "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
