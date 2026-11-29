"""Batch 21 report: hypotheses L1-L3 (PREREGISTRATION_21, Amendment 2 item 1) and descriptive tables.
usage: python3 cm_lf_report.py  -> lf/report.txt, lf/verdicts.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cm_lf_data as D

OUT = f"{HERE}/lf"
ALPHA = 0.05 / 3
SEEDS = range(1, 11)
GR = D.GROUPS + ["ALL"]


def boot_ci(d, n=10000, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def signflip_p(d, n=100000, seed=1):
    rng = np.random.RandomState(seed)
    obs = abs(d.mean())
    s = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float(((np.abs((s * d).mean(1)) >= obs - 1e-12).sum() + 1) / (n + 1))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def per_subject(est_by_subj, side="R", key=None, group="ALL", stat=0):
    key = key or side
    return np.array([est_by_subj[s][key][group][stat] if est_by_subj[s].get(key) and est_by_subj[s][key][group][stat] is not None
                     else np.nan for s in D.CONF])


def main():
    base = json.load(open(f"{OUT}/base.json")); fr = json.load(open(f"{OUT}/frozen.json"))
    rbm = [json.load(open(f"{OUT}/rbm_s{s}.json")) for s in SEEDS]
    bl = fr["BL_star"]
    assert base["BL_star"] == bl

    def rb(lab, side="R", key=None, group="ALL", stat=0):
        return np.nanmean(np.stack([per_subject(r["est"][lab], side, key, group, stat) for r in rbm]), 0)

    def bs(lab, side="R", key=None, group="ALL", stat=0):
        return per_subject(base["est"][lab], side, key, group, stat)

    L = []
    tests = {}

    def test(name, d, predicted_positive=True):
        lo, hi = boot_ci(d); p = signflip_p(d)
        tests[name] = dict(mean=float(d.mean()), ci=[lo, hi], p=p, n=int(len(d)),
                           direction_ok=bool(d.mean() > 0) if predicted_positive else bool(d.mean() < 0),
                           ci_ok=bool(lo > 0) if predicted_positive else bool(hi < 0), per_subject=[float(x) for x in d])

    test("L1a: BL* SD - LG", bs(bl, group="SD") - bs(bl, group="LG"))
    test("L1b: BL* TR - LG", bs(bl, group="TR") - bs(bl, group="LG"))
    test("L2: RT-w0 - RT-wp1", rb("RT-w0") - rb("RT-wp1"))
    test("L3: BL* - RT-wp1", bs(bl) - rb("RT-wp1"))
    adj = holm([tests["L1a: BL* SD - LG"]["p"], tests["L1b: BL* TR - LG"]["p"]])
    tests["L1a: BL* SD - LG"]["p_holm"], tests["L1b: BL* TR - LG"]["p_holm"] = float(adj[0]), float(adj[1])
    tests["L2: RT-w0 - RT-wp1"]["p_holm"] = tests["L2: RT-w0 - RT-wp1"]["p"]
    tests["L3: BL* - RT-wp1"]["p_holm"] = tests["L3: BL* - RT-wp1"]["p"]
    for k, t in tests.items():
        t["supported"] = bool(t["direction_ok"] and t["ci_ok"] and t["p_holm"] < ALPHA)
    verd = {"L1": tests["L1a: BL* SD - LG"]["supported"] and tests["L1b: BL* TR - LG"]["supported"],
            "L2": tests["L2: RT-w0 - RT-wp1"]["supported"], "L3": tests["L3: BL* - RT-wp1"]["supported"]}

    L.append("Batch 21: label-free gait phase pilot (PREREGISTRATION_21 + Amendments 1-2, Addendum S)")
    L.append(f"BL* (chosen on AB06-AB14): {bl}; AO grid point: {fr['AO_selected']}; family alpha per hypothesis {ALPHA:.4f}")
    L.append("Confirmation subjects: " + " ".join(D.CONF))
    L.append("Errors: mean circular absolute error, % of gait cycle, right leg, per-subject means averaged over subjects (RTRBM/PCA/supervised: averaged over 10 splits first)")
    L.append("")
    L.append("== Hypotheses (difference, 95% bootstrap CI over subjects, two-sided sign-flip p, Holm) ==")
    for k, t in tests.items():
        L.append(f"{k}: {t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]  p={t['p']:.2e}  p_holm={t['p_holm']:.2e}  "
                 f"subjects positive {sum(x > 0 for x in t['per_subject'])}/{t['n']}  -> {'SUPPORTED' if t['supported'] else 'not supported'}")
    L.append(f"VERDICTS: {verd}")
    L.append("")
    # descriptive table
    rows = [("PP-vel", "b"), ("PP-int", "b"), (fr["AO_selected"], "b"), ("RT-wp1", "r"), ("RT-w0", "r"), ("RT-canon", "r"),
            ("PCA-frame", "r"), ("PCA-framediff", "r"), ("ORACLE-pair-wp1", "r"), ("SUP-hip", "r"), ("SUP-Pfd", "r"), ("SUP-wp1", "r")]

    def table(title, side="R", key=None, stat=0):
        L.append(f"== {title} ==")
        L.append("estimator".ljust(18) + "".join(g.rjust(8) for g in GR))
        for lab, kind in rows:
            if kind == "r" and lab == "ORACLE-pair-wp1" and side != "R":
                continue
            vals = []
            for g in GR:
                try:
                    v = (bs if kind == "b" else rb)(lab, side, key, g, stat)
                    vals.append(f"{np.nanmean(v):8.2f}")
                except (KeyError, TypeError):
                    vals.append("       -")
            L.append(lab.ljust(18) + "".join(vals))
        L.append("")

    table("Mean error by group, right leg (decision groups LG..TR; TU, SS reported only)")
    table("Median error by group, right leg", stat=1)
    table("Mean error, left leg (reported)", side="L")
    L.append("== Per-subject offset calibration (first 10 strides; reported) ==")
    for lab, kind in rows[:8]:
        try:
            v = (bs if kind == "b" else rb)(lab, "R", "R_subjoff", "ALL")
            L.append(f"{lab.ljust(18)} {np.nanmean(v):6.2f}   (global calibration {np.nanmean((bs if kind == 'b' else rb)(lab)):6.2f})")
        except (KeyError, TypeError):
            pass
    L.append("")
    v5 = bs(fr["AO_selected"], "R", "R_5s", "ALL")
    L.append(f"AO excluding the first 5 s of each trial: {np.nanmean(v5):.2f} (all frames {np.nanmean(bs(fr['AO_selected'])):.2f})")
    L.append(f"AO clamp substeps, confirmation subjects: {sum(base['ao_clamps_conf'].values())} (per subject {base['ao_clamps_conf']})")
    L.append("Development overall error (selection): " + ", ".join(f"{k} {fr['dev_overall'][k][0]:.3f}" for k in ["PP-vel", "PP-int", fr["AO_selected"]]))
    L.append("AO grid (development overall): " + ", ".join(f"{k[3:]} {v[0]:.2f}" for k, v in fr["dev_overall"].items() if k.startswith("AO")))
    L.append("PCA explained variance (PC1, PC2), mean over splits: " + ", ".join(
        f"{lab} {np.mean([r['est'][lab]['_fit']['R']['evr'][0] for r in rbm]):.3f}/{np.mean([r['est'][lab]['_fit']['R']['evr'][1] for r in rbm]):.3f}"
        for lab in ("RT-wp1", "RT-w0", "RT-canon", "PCA-frame", "PCA-framediff")))
    L.append("Oracle pair per split: " + ", ".join(str(r["est"]["ORACLE-pair-wp1"]["_fit"]["R"]["pair"]) for r in rbm))
    L.append("RT-wp1 per split overall (mean over subjects): " + ", ".join(f"{np.nanmean(per_subject(r['est']['RT-wp1'])):.2f}" for r in rbm))
    L.append("RT-w0  per split overall (mean over subjects): " + ", ".join(f"{np.nanmean(per_subject(r['est']['RT-w0'])):.2f}" for r in rbm))
    open(f"{OUT}/report.txt", "w").write("\n".join(L) + "\n")
    json.dump({"verdicts": verd, "tests": tests}, open(f"{OUT}/verdicts.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
