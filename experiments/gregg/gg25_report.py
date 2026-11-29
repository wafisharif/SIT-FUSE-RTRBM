"""PREREGISTRATION_25 report -> gg/p25_report.txt, gg/p25_verdicts.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
from gg_report import boot, exact_p, holm

OUT = f"{HERE}/gg"
F = range(1, 6)


def collect(fname, key_path):
    out = {}
    for f in F:
        d = json.load(open(f"{OUT}/{fname.format(f=f)}"))
        node = d
        for k in key_path:
            node = node[k]
        out.update({s: v for s, v in node.items() if s in G.SUBJ})
    return out


def arr(dct, g="ALL", key=None, stat=0):
    return np.array([(dct[s][key] if key else dct[s])[g][stat] for s in G.SUBJ], dtype=float)


def family(tests):
    T = {}
    for n, d, kind in tests:
        lo, hi = boot(d); T[n] = dict(mean=float(d.mean()), ci=[lo, hi], p=exact_p(d), per_subject=d.tolist(), kind=kind)
    for (n, t), a in zip(T.items(), holm([t["p"] for t in T.values()])):
        t["p_holm"] = float(a)
        t["supported"] = bool(a < .05 and ((t["mean"] > 0 and t["ci"][0] > 0) if t["kind"] == "pos" else (t["mean"] < 0 and t["ci"][1] < 0)))
        t["favourable"] = int(sum((x > 0) if t["kind"] == "pos" else (x < 0) for x in t["per_subject"]))
    return T


def main():
    X = collect("eval_f{f}.json", ["est", "X"]); X = {s: v["R"] for s, v in X.items()}
    AOt = collect("p25A_f{f}.json", ["AO-tuned"]); AOft = collect("p25A_f{f}.json", ["AO-fused-tuned"])
    XS = {s: v["R"] for s, v in collect("eval_SEG7_own_f{f}.json", ["est", "X"]).items()}
    LS = {s: v["R"] for s, v in collect("eval_SEG7_own_f{f}.json", ["est", "LIN"]).items()}
    XS0 = {s: v["R"] for s, v in collect("eval_SEG7_own_f{f}.json", ["est", "X-w0"]).items()}
    AOth = {s: v["R"] for s, v in collect("eval_SEG7_own_f{f}.json", ["est", "AO-thigh"]).items()}
    AOfS = {s: v["R"] for s, v in collect("eval_SEG7_own_f{f}.json", ["est", "AO-fused"]).items()}
    XGm = {s: v["R"] for s, v in collect("eval_G12_SEG_f{f}.json", ["est", "X"]).items()}
    A = family([("A1: AO-tuned - X overall", arr(AOt) - arr(X), "pos"), ("A2: AO-tuned - X at SD", arr(AOt, "SD") - arr(X, "SD"), "pos"),
                ("A3: AO-tuned - X at TR", arr(AOt, "TR") - arr(X, "TR"), "pos")])
    Fm = family([("F1: AO-thigh - X-SEG overall", arr(AOth) - arr(XS), "pos"), ("F2: LIN-SEG - X-SEG overall", arr(LS) - arr(XS), "pos"),
                 ("F3: (X-SEG - X-G12 matched) - 1.0", arr(XS) - arr(XGm) - 1.0, "neg")])
    L = ["PREREGISTRATION_25 (Gregg data, 10 participants, exact sign-flip, Holm within part)", ""]
    sel = [json.load(open(f"{OUT}/p25A_f{f}.json"))["selected"] for f in F]
    L.append(f"Part A: AO gains selected per fold on training participants (tau_w, tau_a): {sel}")
    for fam in (A, Fm):
        for n, t in fam.items():
            L.append(f"{n}: {t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] p={t['p']:.4f} holm={t['p_holm']:.4f} {t['favourable']}/10 -> {'SUPPORTED' if t['supported'] else 'not supported'}")
        L.append("")
    gr = ["LG", "RA", "RD", "SA", "SD", "TR", "ALL"]
    L.append("estimator".ljust(26) + "".join(g.rjust(8) for g in gr))
    for lab, d in (("X (G12, RESULTS_24)", X), ("AO-tuned (hip)", AOt), ("AO-fused-tuned (12 ch)", AOft), ("X-SEG", XS), ("X-SEG-w0", XS0),
                   ("LIN-SEG", LS), ("AO-thigh (frozen gains)", AOth), ("AO-fused SEG7", AOfS), ("X-G12 on SEG frames", XGm)):
        L.append(lab.ljust(26) + "".join(f"{np.nanmean(arr(d, g)):8.2f}" for g in gr))
    # Part D
    L += ["", "Part D: training participants n -> X overall (mean over 10 test participants)"]
    D = {n: {} for n in ("2", "4", "6")}
    for f in F:
        d = json.load(open(f"{OUT}/p25D_f{f}.json"))
        for n in D:
            D[n].update(d["X"][n])
    for n in ("2", "4", "6"):
        L.append(f"  n={n}: overall {np.mean(arr(D[n])):.2f}  SD {np.mean(arr(D[n], 'SD')):.2f}  TR {np.mean(arr(D[n], 'TR')):.2f}")
    L.append(f"  n=8: overall {np.mean(arr(X)):.2f}  SD {np.mean(arr(X, 'SD')):.2f}  TR {np.mean(arr(X, 'TR')):.2f}")
    # Part E
    L += ["", "Part E: running (models trained on walking + stairs only); mean error % over 10 test participants"]
    for lab in ("X", "AO-hip"):
        e = {k: {} for k in ("walk_cal", "run_cal")}
        for f in F:
            d = json.load(open(f"{OUT}/p25E_f{f}.json"))
            for k in e:
                e[k].update(d[lab][k])
        L.append(f"  {lab}: walking calibration {np.mean([e['walk_cal'][s][0] for s in G.SUBJ]):.2f}   running calibration "
                 f"{np.mean([e['run_cal'][s][0] for s in G.SUBJ]):.2f}   (median of medians {np.median([e['run_cal'][s][1] for s in G.SUBJ]):.2f})")
    # Parts B/C
    L += ["", "Parts B/C: left leg and per-participant offset (first 10 right strides)"]
    for lab in ("X", "AO-hip"):
        Ld, Od = {}, {}
        for f in F:
            d = json.load(open(f"{OUT}/p25BC_f{f}.json"))
            Ld.update(d[lab]["L"]); Od.update(d[lab]["R_subjoff"])
        L.append(f"  {lab}: left leg overall {np.mean(arr(Ld)):.2f} (SD {np.mean(arr(Ld, 'SD')):.2f})   per-participant offset overall "
                 f"{np.mean([Od[s]['ALL'][0] for s in Od]):.2f} over {len(Od)} participants")
    txt = "\n".join(L); print(txt); open(f"{OUT}/p25_report.txt", "w").write(txt + "\n")
    json.dump({"A": A, "F": Fm}, open(f"{OUT}/p25_verdicts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
