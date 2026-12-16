"""PREREGISTRATION_30 report: T1-T4 (Holm over 4; exact sign-flip 2^10, bootstrap 10,000 seed 0; supported = Holm p < .05 and
CI on the predicted side) and the descriptive history curves. -> gg/p30_report.txt, gg/p30_verdicts.json, gg/p30_curves.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
from gg_report import boot
from gg27_report import stride_index, family, fmt_tests, table, test

OUT = f"{HERE}/gg"
SPANS = [0, 3, 6, 10, 20, 30, 60]
KS = ["1", "4", "7", "11", "21", "31", "61", "inf"]
MS = lambda frames: f"{1000 * frames / 60:.0f} ms"
DE = [f"DE-{L}" for L in SPANS]
XK = [f"X-k{k}" for k in KS]


def per_subject(level):
    per = {}
    for f in range(1, 6):
        e = json.load(open(f"{OUT}/p30_{level}_f{f}.json"))
        for lab, v in e["est"].items():
            for s in e["test"]:
                per.setdefault(lab, {})[s] = v[s]["R"]
    return per


def val(per, lab, g="ALL"):
    return np.array([per[lab][s][g][0] if per[lab][s][g][0] is not None else np.nan for s in G.SUBJ], float)


def tertiles(level):
    """per participant and estimator: mean error in the low / mid / high stride non-stationarity tertile."""
    res = {}
    for f in range(1, 6):
        e = json.load(open(f"{OUT}/p30_{level}_f{f}.json")); z = np.load(f"{OUT}/p30_{level}_f{f}.npz")
        for s in e["test"]:
            trials = G.subject(s)                      # labels (phR) are identical for the G12 and SEG7 streams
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
    return res


def saturation(errs, xs):
    """errs: (participants, spans) with column 0 = no history. Per participant, the shortest span reaching 90 % of its largest gain."""
    out = []
    for e in errs:
        gain = e[0] - e; g = gain.max()
        out.append(np.nan if g <= 0 else xs[int(np.argmax(gain >= 0.9 * g))])
    return np.array(out, float)


def main():
    P = {lv: per_subject(lv) for lv in ("J12", "C2")}
    A = {lv: tertiles(lv) for lv in ("J12", "C2")}
    T = {}
    test("T1: DE-0 - DE-10 at J12 (167 ms of history helps)", val(P["J12"], "DE-0") - val(P["J12"], "DE-10"), T)
    test("T2: DE-0 - DE-10 at C2", val(P["C2"], "DE-0") - val(P["C2"], "DE-10"), T)
    test("T3: X-k1 - X-kinf at J12 (the RTRBM's memory helps)", val(P["J12"], "X-k1") - val(P["J12"], "X-kinf"), T)
    gainA = np.array([[A["J12"][s]["DE-0"][j] - A["J12"][s]["DE-10"][j] for j in range(3)] for s in G.SUBJ])
    test("T4: history gain, high minus low steadiness tertile, J12", gainA[:, 2] - gainA[:, 0], T)
    family(T)
    rep = ["=== PREREGISTRATION_30: how much history does the encoder need? (Holm over 4) ===", *fmt_tests(T), ""]
    curves = {}
    for lv in ("J12", "C2"):
        de = np.stack([val(P[lv], l) for l in DE], 1); xk = np.stack([val(P[lv], l) for l in XK], 1)
        rep += table([("DE (explicit)", list(de.mean(0)))], [MS(L) for L in SPANS], f"  {lv}: mean error vs history length, delay-embedded encoder")
        rep += [f"    95 % CI of the gain over no history: " + ", ".join(f"{MS(L)} {boot(de[:, 0] - de[:, i])[0]:+.2f}..{boot(de[:, 0] - de[:, i])[1]:+.2f}" for i, L in enumerate(SPANS) if i)]
        rep += [f"    participants better than no history: " + ", ".join(f"{MS(L)} {int((de[:, i] < de[:, 0]).sum())}/10" for i, L in enumerate(SPANS) if i)]
        rep += table([("RTRBM (cut to k)", list(xk.mean(0)))], [f"k={k}" for k in KS], f"  {lv}: mean error vs RTRBM memory (k frames, inf = unlimited)")
        rep += [f"    95 % CI of the gain over k=1: " + ", ".join(f"k={k} {boot(xk[:, 0] - xk[:, i])[0]:+.2f}..{boot(xk[:, 0] - xk[:, i])[1]:+.2f}" for i, k in enumerate(KS) if i)]
        best = int(np.argmin(de.mean(0)))
        d = de[:, -1] - de[:, best]; lo, hi = boot(d)
        satD = saturation(de, np.array(SPANS) * 1000 / 60)
        satX = saturation(xk[:, :-1], np.array([int(k) for k in KS[:-1]]) * 1000 / 60)
        rep += [f"    best DE span {MS(SPANS[best])}; 1000 ms minus best: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], worse in {int((d > 0).sum())}/10",
                f"    saturation (shortest span with 90 % of the participant's largest gain): DE median {np.nanmedian(satD):.0f} ms "
                f"[{np.nanmin(satD):.0f}, {np.nanmax(satD):.0f}]; RTRBM (finite k) median {np.nanmedian(satX):.0f} ms [{np.nanmin(satX):.0f}, {np.nanmax(satX):.0f}]"]
        for nm, labs in (("DE", DE), ("RTRBM", XK)):
            rows = [(l, [np.nanmean(val(P[lv], l, g)) for g in G.GROUPS[:6]]) for l in labs]
            rep += table(rows, G.GROUPS[:6], f"  {lv} {nm} curve by condition group")
            rows = [(l, [np.mean([A[lv][s][l][j] for s in G.SUBJ]) for j in range(3)]) for l in labs]
            rep += table(rows, ["steady", "mid", "unsteady"], f"  {lv} {nm} curve by stride steadiness tertile")
        rep.append("")
        curves[lv] = {"DE": de.tolist(), "X": xk.tolist(), "DE_spans_ms": [1000 * L / 60 for L in SPANS], "X_k": KS,
                      "best_span_ms": 1000 * SPANS[best] / 60, "long_minus_best": [float(d.mean()), lo, hi], "sat_DE_ms": satD.tolist(), "sat_X_ms": satX.tolist(),
                      "tertiles": {l: [[A[lv][s][l][j] for j in range(3)] for s in G.SUBJ] for l in DE + XK}}
    rep += ["  reconstruction (fraction of training windows explained, mean over folds) per DE span:"]
    for lv in ("J12", "C2"):
        row = []
        for L in SPANS:
            d = [json.load(open(f"{OUT}/models_29/{lv}/DE_f{f}/done.json" if L == 10 else f"{OUT}/models_30/{lv}/DE_L{L}_f{f}/done.json"))["explained"] for f in range(1, 6)]
            row.append(f"{MS(L)} {np.mean(d):.3f}")
        rep.append(f"    {lv}: " + ", ".join(row))
    txt = "\n".join(rep)
    open(f"{OUT}/p30_report.txt", "w").write(txt)
    json.dump({"T": T}, open(f"{OUT}/p30_verdicts.json", "w"), indent=1)
    json.dump(curves, open(f"{OUT}/p30_curves.json", "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
