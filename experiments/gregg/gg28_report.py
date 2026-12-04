"""PREREGISTRATION_28 report. Part K (Camargo, 13 subjects): sign-flip 100,000 random flips (seed 1), bootstrap
10,000 (seed 0), Holm over 4. Part V (Gregg, 10): exact sign-flip 2^10, bootstrap 10,000 (seed 0), Holm over 3.
Supported = Holm p < .05 and the CI on the predicted (positive) side.
-> gg/p28_report.txt, gg/p28_verdicts.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CAM = f"{REPO}/experiments/camargo"
sys.path.insert(0, HERE)
import gg_data as G
import gg_report as GRp
from gg27_report import per_subject, val, family, fmt_tests, table

OUT = f"{HERE}/gg"


def cam_stats():
    sys.path.insert(0, CAM)
    import cm_lf_data as D
    from cm_lf_report import boot_ci, holm, signflip_p
    lin = json.load(open(f"{CAM}/k28/lin1.json")); base = json.load(open(f"{CAM}/lf/base.json")); ao = base["AO_selected"]
    assert ao == "AO_w4.0_a2.0"
    runs = [json.load(open(f"{CAM}/ph22/conf_s{s}.json")) for s in range(1, 11)]
    L = lambda g="ALL", key="R": np.array([lin["est"][s][key][g][0] for s in D.CONF])
    B = lambda name, g="ALL", key="R": np.array([base["est"][name][s][key][g][0] for s in D.CONF])
    X = lambda g="ALL": np.array([np.mean([r["est"]["X"][s]["R"][g][0] for r in runs]) for s in D.CONF])
    T = {}
    for name, d in (("K1: PP-vel - LIN-1 overall", B("PP-vel") - L()), ("K2: AO-hip - LIN-1 overall", B(ao) - L()),
                    ("K3: AO-hip - LIN-1 at SD", B(ao, "SD") - L("SD")), ("K4: AO-hip - LIN-1 at TR", B(ao, "TR") - L("TR"))):
        lo, hi = boot_ci(d)
        T[name] = dict(mean=float(d.mean()), ci=[lo, hi], p=signflip_p(d), per_subject=d.tolist(), pos=int((d > 0).sum()))
    for (n, t), a in zip(T.items(), holm([t["p"] for t in T.values()])):
        t["holm"] = float(a); t["supported"] = bool(a < 0.05 and t["ci"][0] > 0)
    groups = ["LG", "RA", "RD", "SA", "SD", "TR", "ALL"]
    rows = [("LIN-1 (hip)", [L(g).mean() for g in groups]), ("PP-vel (hip)", [B("PP-vel", g).mean() for g in groups]),
            ("AO-hip", [B(ao, g).mean() for g in groups]), ("X (P14, b22)", [X(g).mean() for g in groups])]
    so = [s for s in D.CONF if "R_subjoff" in lin["est"][s]]
    rep = ["=== Part K: single hip channel on Camargo confirmation subjects (13) ===",
           *[f"  {n:40s} {t['mean']:+7.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]  p {t['p']:.5f}  Holm {t['holm']:.5f}  "
             f"{t['pos']}/13  {'SUPPORTED' if t['supported'] else 'not supported'}" for n, t in T.items()],
           *table(rows, groups, "  mean error by group (% of cycle, right leg)"),
           f"  (reported) LIN-1 with per-subject first-10-stride offset: {np.mean([lin['est'][s]['R_subjoff']['ALL'][0] for s in so]):.2f} "
           f"(n = {len(so)}; global offset on the same subjects {np.mean([lin['est'][s]['R']['ALL'][0] for s in so]):.2f})",
           f"  (reported) medians overall: LIN-1 {np.median([lin['est'][s]['R']['ALL'][1] for s in D.CONF]):.2f}, "
           f"AO-hip {np.median([base['est'][ao][s]['R']['ALL'][1] for s in D.CONF]):.2f}",
           f"  LIN-1 calibration {lin['cal']}, plane pair (rad/frame, R^2) {lin['pair_scores']}", ""]
    return T, rep


def part_v():
    def per28(level):
        per = {}
        for f in range(1, 6):
            e = json.load(open(f"{OUT}/p28_{level}_f{f}.json"))
            for lab, v in e["est"].items():
                for s in e["test"]:
                    per.setdefault(lab, {})[s] = v[s]["R"]
        return per
    C1v, J1v, C1, J1 = per28("C1v"), per28("J1v"), per_subject("C1"), per_subject("J1")
    T = {}
    for n, d in (("V1: X-C1 - X-C1v (time-linked channel removes collapse)", val(C1, "X") - val(C1v, "X")),
                 ("V2: X-w0 - X at C1v", val(C1v, "X-w0") - val(C1v, "X")),
                 ("V3: X-w0 - X at J1v", val(J1v, "X-w0") - val(J1v, "X"))):
        lo, hi = GRp.boot(d)
        T[n] = dict(mean=float(d.mean()), ci=[lo, hi], p=GRp.exact_p(d), per_subject=d.tolist(), pos=int((d > 0).sum()))
    family(T)
    rows = []
    for lab in ("X", "X-w0", "LIN"):
        rows.append((lab, [np.mean(val(P, lab)) for P in (C1, C1v, J1, J1v)]))
    rep = ["=== Part V: one channel plus its first difference (Gregg, 10) ===", *fmt_tests(T),
           *table(rows, ["C1", "C1v", "J1", "J1v"], "  mean error (% of cycle, overall)")]
    for nm, P in (("C1v", C1v), ("J1v", J1v)):
        rep += table([(lab, [np.mean(val(P, lab, g)) for g in G.GROUPS[:6]]) for lab in ("X", "X-w0", "LIN")], G.GROUPS[:6], f"  {nm} by group")
    rep += [f"  (reported) X-C1v vs the batch 27 thigh phase portrait LIN-C1: {np.mean(val(C1v, 'X')):.2f} vs {np.mean(val(C1, 'LIN')):.2f} "
            f"(X better in {int((val(C1v, 'X') < val(C1, 'LIN')).sum())}/10)",
            f"  (reported) X-J1v vs the batch 27 hip phase portrait LIN-J1: {np.mean(val(J1v, 'X')):.2f} vs {np.mean(val(J1, 'LIN')):.2f} "
            f"(X better in {int((val(J1v, 'X') < val(J1, 'LIN')).sum())}/10)", "",
            "  training (mean over folds): final MSE canon_wp1 / w0, ratio, max |W'|"]
    for lv, root in (("C1", "models_27"), ("C1v", "models_28"), ("J1", "models_27"), ("J1v", "models_28")):
        d = {m: [json.load(open(f"{OUT}/{root}/{lv}/{m}_f{f}/done.json")) for f in range(1, 6)] for m in ("canon_wp1", "w0")}
        a, b = np.mean([x["train_mse_final"] for x in d["canon_wp1"]]), np.mean([x["train_mse_final"] for x in d["w0"]])
        rep.append(f"    {lv:4s} {a:8.2f} / {b:8.2f}  ratio {a / b:.3f}  |W'|max {np.mean([x['wprime_absmax'] for x in d['canon_wp1']]):.3f}")
    return T, rep


def mi_table():
    rep = ["", "=== Memory-use index (reported): share of hidden-state variance that comes from the previous state ===",
           "  level      MI canon_wp1 (mean over folds)   MI w0 (check, ~0)   recurrence gain Delta (X-w0 - X)"]
    V27 = json.load(open(f"{OUT}/p27_verdicts.json"))
    deltas = {}
    for fam, levels in (("C", ["C7", "C4", "C2", "C1"]), ("J", ["J12", "J7", "J2", "J1"])):
        D = np.array(V27[fam + "_delta"])
        for i, lv in enumerate(levels):
            deltas[lv] = float(D[:, i].mean())
    for lv in ("C1v", "J1v"):
        P = {}
        for f in range(1, 6):
            e = json.load(open(f"{OUT}/p28_{lv}_f{f}.json"))
            for s in e["test"]:
                P[s] = e["est"]["X-w0"][s]["R"]["ALL"][0] - e["est"]["X"][s]["R"]["ALL"][0]
        deltas[lv] = float(np.mean(list(P.values())))
    out = {}
    for inp in ("SEG7", "G12"):
        mi = json.load(open(f"{OUT}/p28_mi_{inp}.json"))
        for lv, v in mi.items():
            out[lv] = dict(mi=float(np.mean(v["canon_wp1"])), mi_w0=float(np.mean(v["w0"])), delta=deltas[lv])
            rep.append(f"  {lv:6s}     {out[lv]['mi']:.4f}                            {out[lv]['mi_w0']:.1e}             {deltas[lv]:+.2f}")
    return out, rep


def main():
    TK, rk = cam_stats()
    TV, rv = part_v()
    MI, rm = mi_table()
    txt = "\n".join(rk + rv + rm)
    open(f"{OUT}/p28_report.txt", "w").write(txt)
    json.dump({"K": TK, "V": TV, "MI": MI}, open(f"{OUT}/p28_verdicts.json", "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
