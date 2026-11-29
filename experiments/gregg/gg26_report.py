"""PREREGISTRATION_26 confirmation report (Gregg): H1-H4, Holm over 4. -> gg/p26_report.txt, gg/p26_verdicts.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
from gg25_report import arr, collect, family

OUT = f"{HERE}/gg"


def R(fname, lab):
    return {s: v["R"] for s, v in collect(fname, ["est", lab]).items()}


def main():
    XhS, XdS = R("eval_SEG7_own_harmonic_f{f}.json", "X"), R("eval_SEG7_own_f{f}.json", "X")
    AOth, AOfS = R("eval_SEG7_own_f{f}.json", "AO-thigh"), R("eval_SEG7_own_f{f}.json", "AO-fused")
    XhG, XdG = R("eval_harmonic_f{f}.json", "X"), R("eval_f{f}.json", "X")
    T = family([("H1: AO-thigh - Xharm-SEG overall", arr(AOth) - arr(XhS), "pos"),
                ("H2: Xdom-SEG - Xharm-SEG overall", arr(XdS) - arr(XhS), "pos"),
                ("H3: (Xharm-G12 - Xdom-G12) - 0.5", arr(XhG) - arr(XdG) - 0.5, "neg"),
                ("H4: AO-fused-SEG - Xharm-SEG overall", arr(AOfS) - arr(XhS), "pos")])
    L = ["PREREGISTRATION_26 confirmation (Gregg, 10 participants, exact sign-flip, Holm over 4)", ""]
    for n, t in T.items():
        L.append(f"{n}: {t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] p={t['p']:.4f} holm={t['p_holm']:.4f} {t['favourable']}/10 -> {'SUPPORTED' if t['supported'] else 'not supported'}")
    gr = ["LG", "RA", "RD", "SA", "SD", "TR", "ALL"]
    L += ["", "estimator".ljust(24) + "".join(g.rjust(8) for g in gr)]
    rows = [("X-harm SEG7", XhS), ("X-harm-w0 SEG7", R("eval_SEG7_own_harmonic_f{f}.json", "X-w0")),
            ("LIN-harm SEG7", R("eval_SEG7_own_harmonic_f{f}.json", "LIN")), ("X-dom SEG7", XdS), ("AO-thigh SEG7", AOth),
            ("AO-fused SEG7", AOfS), ("X-harm G12", XhG), ("X-dom G12", XdG)]
    for lab, d in rows:
        L.append(lab.ljust(24) + "".join(f"{np.nanmean(arr(d, g)):8.2f}" for g in gr))
    L.append("")
    for fn in ("eval_SEG7_own_harmonic_f{f}.json", "eval_harmonic_f{f}.json"):
        sel = []
        for f in range(1, 6):
            ps = json.load(open(f"{OUT}/{fn.format(f=f)}"))["pair_scores"]["X"]
            best = max(ps, key=lambda p: p[1]); sel.append(round(best[0] * 60 / (2 * np.pi), 2))
        L.append(f"{fn.split('_f')[0]}: selected pair frequency per fold (Hz) {sel}")
    txt = "\n".join(L); print(txt); open(f"{OUT}/p26_report.txt", "w").write(txt + "\n")
    json.dump(T, open(f"{OUT}/p26_verdicts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
