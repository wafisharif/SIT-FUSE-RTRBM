"""Batch 23 Parts B and C report (PREREGISTRATION_23). -> ph23/BC_report.txt, ph23/B_verdicts.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cm_lf_data as D
from cm_lf_report import boot_ci, holm, signflip_p

OUT = f"{HERE}/ph23"
G = ["LG", "RA", "RD", "SA", "SD", "TR", "ALL"]


def main():
    B = [json.load(open(f"{OUT}/B_s{s}.json")) for s in range(1, 11)]
    C = [json.load(open(f"{OUT}/C_s{s}.json")) for s in range(1, 11)]
    base = json.load(open(f"{HERE}/lf/base.json")); gy = json.load(open(f"{OUT}/aogyro.json"))
    conf = lambda runs, lab, g: np.array([np.mean([r["est"][lab][s][g][0] for r in runs]) for s in D.CONF])
    dev = lambda runs, lab, g: float(np.mean([r["est"][lab][s][g][0] for r in runs for s in r["held"]]))
    aoh = lambda g: np.array([base["est"]["AO_w4.0_a2.0"][s]["R"][g][0] for s in D.CONF])
    T = {}
    for n, d in (("B1: AO-hip - X-IMU overall", aoh("ALL") - conf(B, "X-IMU", "ALL")),
                 ("B2: AO-hip - X-IMU at SD", aoh("SD") - conf(B, "X-IMU", "SD")),
                 ("B3: LIN-IMU - X-IMU overall", conf(B, "LIN-IMU", "ALL") - conf(B, "X-IMU", "ALL"))):
        lo, hi = boot_ci(d); T[n] = dict(mean=float(d.mean()), ci=[lo, hi], p=signflip_p(d), per_subject=d.tolist(), pos=int((d > 0).sum()))
    for (n, t), a in zip(T.items(), holm([t["p"] for t in T.values()])):
        t["p_holm"] = float(a); t["supported"] = bool(t["mean"] > 0 and t["ci"][0] > 0 and a < .05)
    L = ["Batch 23 Part B: IMU-only estimator (frozen batch 22 pipeline on 24 IMU channels)", "== Confirmatory (AB15-AB30, Holm over 3) =="]
    for n, t in T.items():
        L.append(f"{n}: {t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] p={t['p']:.2e} holm={t['p_holm']:.2e} {t['pos']}/13 -> {'SUPPORTED' if t['supported'] else 'not supported'}")
    L += ["", "== Confirmation means (AB15-AB30) ==", "estimator".ljust(16) + "".join(g.rjust(8) for g in G)]
    L.append("AO-hip (mocap)".ljust(16) + "".join(f"{aoh(g).mean():8.2f}" for g in G))
    L.append("AO-thigh-gyro".ljust(16) + "".join(f"{np.mean([gy['est'][s][g][0] for s in D.CONF]):8.2f}" for g in G))
    for lab in ("X-IMU", "X-IMU-w0", "LIN-IMU"):
        L.append(lab.ljust(16) + "".join(f"{conf(B, lab, g).mean():8.2f}" for g in G))
    L += ["", "== Development means (AB06-AB14 held-out, 40 cells) ==", "estimator".ljust(16) + "".join(g.rjust(8) for g in G)]
    for lab in ("X-IMU", "X-IMU-w0", "LIN-IMU"):
        L.append(lab.ljust(16) + "".join(f"{dev(B, lab, g):8.2f}" for g in G))
    L.append("AO-thigh-gyro".ljust(16) + "".join(f"{np.mean([gy['est'][s][g][0] for s in D.DEV]):8.2f}" for g in G) + "   (all 9 dev subjects; calibrated on them)")
    L.append("X-IMU per split (conf overall): " + ", ".join(f"{np.mean([r['est']['X-IMU'][s]['ALL'][0] for s in D.CONF]):.2f}" for r in B))
    L.append("LIN-IMU per split (conf overall): " + ", ".join(f"{np.mean([r['est']['LIN-IMU'][s]['ALL'][0] for s in D.CONF]):.2f}" for r in B))
    L += ["", "Batch 23 Part C (reported only): loop bandwidth for X on P14", "estimator".ljust(16) + "".join(g.rjust(8) for g in G) + "   | dev ALL"]
    for lab in ("X-pll0.5", "X-pll1", "X-pll2"):
        L.append(lab.ljust(16) + "".join(f"{conf(C, lab, g).mean():8.2f}" for g in G) + f"   | {dev(C, lab, 'ALL'):.2f}")
    txt = "\n".join(L); print(txt); open(f"{OUT}/BC_report.txt", "w").write(txt + "\n")
    json.dump(T, open(f"{OUT}/B_verdicts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
