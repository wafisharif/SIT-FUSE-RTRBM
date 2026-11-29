"""Batch 22 confirmation report: C1-C5 (PREREGISTRATION_22), Holm over five at alpha .05, plus descriptives.
usage: python3 cm_ph22_report.py -> ph22/report.txt, ph22/verdicts.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cm_lf_data as D
from cm_lf_report import boot_ci, holm, signflip_p

OUT = f"{HERE}/ph22"
GR = ["LG", "RA", "RD", "SA", "SD", "TR", "TU", "SS", "ALL"]


def main():
    fr = json.load(open(f"{OUT}/frozen.json"))
    runs = [json.load(open(f"{OUT}/conf_s{s}.json")) for s in range(1, 11)]
    base = json.load(open(f"{HERE}/lf/base.json")); ao_name = base["AO_selected"]
    assert ao_name == "AO_w4.0_a2.0" and base["BL_star"] == ao_name

    def est(lab, g="ALL", side="R", key=None, stat=0):
        key = key or side
        return np.array([np.mean([r["est"][lab][s][key][g][stat] for r in runs]) for s in D.CONF])

    def ao(g="ALL", side="R", key=None, stat=0):
        key = key or side
        return np.array([base["est"][ao_name][s][key][g][stat] for s in D.CONF])

    T = {}

    def add(name, d, positive=True):
        lo, hi = boot_ci(d); p = signflip_p(d)
        T[name] = dict(mean=float(d.mean()), ci=[lo, hi], p=p, per_subject=[float(x) for x in d],
                       direction_ok=bool(d.mean() > 0) if positive else bool(d.mean() < 0),
                       ci_ok=bool(lo > 0) if positive else bool(hi < 0))
    add("C1: AO - X at SD", ao("SD") - est("X", "SD"))
    add("C2: AO - X at TR", ao("TR") - est("X", "TR"))
    add("C3: (X - AO at LG) - 1.0", est("X", "LG") - ao("LG") - 1.0, positive=False)
    add("C4: AO - X overall", ao() - est("X"))
    add("C5: LIN - X overall", est("LIN") - est("X"))
    names = list(T)
    adj = holm([T[n]["p"] for n in names])
    for n, a in zip(names, adj):
        T[n]["p_holm"] = float(a); T[n]["supported"] = bool(T[n]["direction_ok"] and T[n]["ci_ok"] and a < 0.05)
    L = ["Batch 22 confirmation: unsupervised streaming phase estimator (PREREGISTRATION_22)",
         f"X = {fr['X']} on {fr['input']}; LIN = {fr['LIN']}; AO = {ao_name} (batch 21 frozen calibration)",
         "Subjects AB15-AB30 (13); errors: right-leg mean circular error (% cycle), per subject averaged over 10 splits", "",
         "== Confirmatory contrasts (Holm over 5, alpha .05) =="]
    for n in names:
        t = T[n]
        L.append(f"{n}: {t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]  p={t['p']:.2e}  p_holm={t['p_holm']:.2e}  "
                 f"favourable subjects {sum((x > 0) if not n.startswith('C3') else (x < 0) for x in t['per_subject'])}/13  -> "
                 f"{'SUPPORTED' if t['supported'] else 'not supported'}")
    L.append("")
    for title, side, stat in (("Mean error by group, right leg", "R", 0), ("Median error by group, right leg", "R", 1),
                              ("Mean error by group, left leg (reported)", "L", 0)):
        L.append(f"== {title} ==")
        L.append("estimator".ljust(12) + "".join(g.rjust(8) for g in GR))
        L.append("AO".ljust(12) + "".join(f"{np.mean(ao(g, side, stat=stat)):8.2f}" for g in GR))
        for lab in ("X", "X_w0", "LIN"):
            L.append(lab.ljust(12) + "".join(f"{np.mean(est(lab, g, side, stat=stat)):8.2f}" for g in GR))
        L.append("")
    L.append("Per-subject offset calibration (first 10 strides): " + ", ".join(
        f"{lab} {np.mean(est(lab, key='R_subjoff')):.2f}" for lab in ("X", "X_w0", "LIN")) +
        f", AO {np.mean(ao(key='R_subjoff')):.2f}")
    L.append("X per split overall: " + ", ".join(f"{np.mean([r['est']['X'][s]['R']['ALL'][0] for s in D.CONF]):.2f}" for r in runs))
    L.append("LIN per split overall: " + ", ".join(f"{np.mean([r['est']['LIN'][s]['R']['ALL'][0] for s in D.CONF]):.2f}" for r in runs))
    L.append(f"X_w0 - X overall (reported): {np.mean(est('X_w0') - est('X')):+.3f}, subjects X better {(est('X_w0') > est('X')).sum()}/13")
    L.append("dev_check (library vs development code, max abs diff): " + str({r["seed"]: r["dev_check"]["X"] for r in runs}))
    sc = json.load(open(f"{OUT}/stream_check.json"))
    L.append(f"Streaming: frame-by-frame vs batch max diff {sc['max_abs_phase_diff_rad']:.1e} rad; {sc['ms_mean']:.3f} ms/frame mean, p99 {sc['ms_p99']:.3f} ms")
    verd = {n.split(":")[0]: T[n]["supported"] for n in names}
    L.append(f"VERDICTS: {verd}")
    open(f"{OUT}/report.txt", "w").write("\n".join(L) + "\n")
    json.dump({"verdicts": verd, "tests": T}, open(f"{OUT}/verdicts.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
