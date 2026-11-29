"""Batch 23 Part A (PREREGISTRATION_23): adaptive oscillator on each of the 14 P channels, AO-best and AO-fused.
stages: psi (all subjects) | dev (AB06-AB14 only -> ph23/frozenA.json) | conf (-> ph23/A_conf.json) | report"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cm_lf_data as D
import cm_lf_est as E
import cm_lf_run as LR
from cm_lf_report import boot_ci, holm, signflip_p

OUT = f"{HERE}/ph23"
TW, TA = 4.0, 2.0
NCH = 14


def chan_stats():
    f = f"{OUT}/chan_stats.json"
    if os.path.exists(f):
        return json.load(open(f))
    s = np.zeros(NCH); ss = np.zeros(NCH); n = 0
    for subj in D.DEV:
        for tr in D.subject(subj):
            x = tr["P"].astype(np.float64); s += x.sum(0); ss += (x ** 2).sum(0); n += len(x)
    m = s / n
    out = {"mean": m.tolist(), "sd": np.sqrt(ss / n - m ** 2).tolist(), "n": int(n)}
    json.dump(out, open(f, "w"), indent=1)
    return out


def stage_psi():
    st = chan_stats(); mu, sd = np.array(st["mean"]), np.array(st["sd"])
    for subj in D.DEV + D.CONF:
        f = f"{OUT}/aochan_{subj}.npz"
        if os.path.exists(f):
            continue
        res = [[] for _ in range(NCH)]; cl = np.zeros(NCH, int)
        for tr in D.subject(subj):
            c = LR.cand(tr)
            for j in range(NCH):
                p, k = E.ao((tr["P"][:, j] - mu[j]) / sd[j], TW, TA)
                res[j].append(p[c]); cl[j] += k
        np.savez(f, psi=np.stack([np.concatenate(r) for r in res], 1), clamps=cl)
        print(subj, "done", flush=True)


def errs(ps_cal, ft, m):
    return E.circ_err_pct(ps_cal[m], ft["phR"][m])


def stage_dev():
    f = f"{OUT}/frozenA.json"
    assert not os.path.exists(f)
    fts = {s: LR.frame_table(s) for s in D.DEV}; ps = {s: np.load(f"{OUT}/aochan_{s}.npz")["psi"] for s in D.DEV}
    cal, dev_overall = [], []
    for j in range(NCH):
        ms = {s: LR.mask(fts[s], "R", True) for s in D.DEV}
        sg, dl = E.calibrate(np.concatenate([ps[s][ms[s], j] for s in D.DEV]), np.concatenate([fts[s]["phR"][ms[s]] for s in D.DEV]))
        cal.append([int(sg), float(dl)])
        per = []
        for s in D.DEV:
            m = LR.mask(fts[s], "R", False)
            e = E.circ_err_pct(E.apply_cal(ps[s][m, j], sg, dl), fts[s]["phR"][m])
            per.append(LR.summarize(e, fts[s]["grp"][m])["ALL"][0])
        dev_overall.append(float(np.mean(per)))
    import cm_split as S
    cols = S.global_data()[3]
    best = int(np.argmin(dev_overall))
    json.dump({"cal": cal, "dev_overall": dev_overall, "channels": cols, "best": best, "best_name": cols[best],
               "written": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f, "w"), indent=1)
    print("AO-best channel:", cols[best], round(dev_overall[best], 3))
    for c, v in sorted(zip(cols, dev_overall), key=lambda x: x[1]):
        print(f"  {c:18s} {v:.3f}")


def fused(P, cal):
    z = np.zeros(len(P), complex)
    for j, (sg, dl) in enumerate(cal):
        z += np.exp(1j * E.apply_cal(P[:, j], sg, dl))
    return np.mod(np.angle(z), 2 * np.pi)


def stage_conf():
    fr = json.load(open(f"{OUT}/frozenA.json")); cal = fr["cal"]; b = fr["best"]
    res = {"best": fr["best_name"], "est": {"AO-best": {}, "AO-fused": {}, **{f"AO-{c}": {} for c in fr["channels"]}}}
    for s in D.CONF:
        ft = LR.frame_table(s); P = np.load(f"{OUT}/aochan_{s}.npz")["psi"]; m = LR.mask(ft, "R", False)
        g = ft["grp"][m]
        res["est"]["AO-best"][s] = LR.summarize(E.circ_err_pct(E.apply_cal(P[m, b], *cal[b]), ft["phR"][m]), g)
        res["est"]["AO-fused"][s] = LR.summarize(E.circ_err_pct(fused(P[m], cal), ft["phR"][m]), g)
        for j, c in enumerate(fr["channels"]):
            res["est"][f"AO-{c}"][s] = LR.summarize(E.circ_err_pct(E.apply_cal(P[m, j], *cal[j]), ft["phR"][m]), g)
    json.dump(res, open(f"{OUT}/A_conf.json", "w"), indent=1)


def stage_report():
    A = json.load(open(f"{OUT}/A_conf.json"))
    runs = [json.load(open(f"{HERE}/ph22/conf_s{s}.json")) for s in range(1, 11)]
    X = lambda g: np.array([np.mean([r["est"]["X"][s]["R"][g][0] for r in runs]) for s in D.CONF])
    ao = lambda k, g: np.array([A["est"][k][s][g][0] for s in D.CONF])
    T = {}
    for name, d in (("A1: AO-best - X overall", ao("AO-best", "ALL") - X("ALL")), ("A2: AO-fused - X overall", ao("AO-fused", "ALL") - X("ALL")),
                    ("A3: AO-best - X at SD", ao("AO-best", "SD") - X("SD")), ("A4: AO-fused - X at SD", ao("AO-fused", "SD") - X("SD"))):
        lo, hi = boot_ci(d); T[name] = dict(mean=float(d.mean()), ci=[lo, hi], p=signflip_p(d), per_subject=d.tolist(), pos=int((d > 0).sum()))
    adj = holm([t["p"] for t in T.values()])
    for (n, t), a in zip(T.items(), adj):
        t["p_holm"] = float(a); t["supported"] = bool(t["mean"] > 0 and t["ci"][0] > 0 and a < .05)
    L = [f"Batch 23 Part A. AO-best channel (chosen on AB06-AB14): {A['best']}", ""]
    for n, t in T.items():
        L.append(f"{n}: {t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] p={t['p']:.2e} holm={t['p_holm']:.2e} {t['pos']}/13 -> {'SUPPORTED' if t['supported'] else 'not supported'}")
    G = ["LG", "RA", "RD", "SA", "SD", "TR", "ALL"]
    L += ["", "estimator".ljust(22) + "".join(g.rjust(8) for g in G), "X".ljust(22) + "".join(f"{X(g).mean():8.2f}" for g in G)]
    for k in sorted(A["est"], key=lambda k: np.mean(ao(k, "ALL"))):
        L.append(k.ljust(22) + "".join(f"{ao(k, g).mean():8.2f}" for g in G))
    txt = "\n".join(L); print(txt); open(f"{OUT}/A_report.txt", "w").write(txt + "\n")
    json.dump(T, open(f"{OUT}/A_verdicts.json", "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"psi": stage_psi, "dev": stage_dev, "conf": stage_conf, "report": stage_report}[sys.argv[1]]()
