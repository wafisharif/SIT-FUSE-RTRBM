"""PREREGISTRATION_24 report: G1-G6 on 10 external subjects. Exact two-sided sign-flip over 2^10, bootstrap CI
(10,000, seed 0), Holm over 6 at alpha .05. -> gg/report.txt, gg/verdicts.json"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G

OUT = f"{HERE}/gg"
SIGNS = np.array(list(itertools.product([-1, 1], repeat=10)))


def exact_p(d):
    return float(np.mean(np.abs((SIGNS * d).mean(1)) >= abs(d.mean()) - 1e-12))


def boot(d, n=10000, seed=0):
    m = d[np.random.RandomState(seed).randint(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def main():
    ev = [json.load(open(f"{OUT}/eval_f{f}.json")) for f in range(1, 6)]
    per = {}
    for e in ev:
        for lab, v in e["est"].items():
            for s in e["test"]:
                per.setdefault(lab, {})[s] = v[s]
    val = lambda lab, g, key="R", stat=0: np.array([per[lab][s][key][g][stat] for s in G.SUBJ], dtype=float)
    T = {}
    for n, d in (("G1: AO-hip - X overall", val("AO-hip", "ALL") - val("X", "ALL")),
                 ("G2: AO-hip - X at SD", val("AO-hip", "SD") - val("X", "SD")),
                 ("G3: AO-hip - X at TR", val("AO-hip", "TR") - val("X", "TR")),
                 ("G4: AO-fused - X overall", val("AO-fused", "ALL") - val("X", "ALL")),
                 ("G5: LIN - X overall", val("LIN", "ALL") - val("X", "ALL")),
                 ("G6: X-w0 - X overall", val("X-w0", "ALL") - val("X", "ALL"))):
        lo, hi = boot(d); T[n] = dict(mean=float(d.mean()), ci=[lo, hi], p=exact_p(d), per_subject=d.tolist(), pos=int((d > 0).sum()))
    for (n, t), a in zip(T.items(), holm([t["p"] for t in T.values()])):
        t["p_holm"] = float(a); t["supported"] = bool(t["mean"] > 0 and t["ci"][0] > 0 and a < .05)
    L = ["PREREGISTRATION_24: external validation, Gregg-lab dataset (10 subjects, 5 folds; trained per fold)", "",
         "== Confirmatory (exact sign-flip, Holm over 6) =="]
    for n, t in T.items():
        L.append(f"{n}: {t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] p={t['p']:.4f} holm={t['p_holm']:.4f} {t['pos']}/10 -> {'SUPPORTED' if t['supported'] else 'not supported'}")
    gr = G.GROUPS + ["ALL"]
    for title, key, stat in (("Mean error (% cycle), right leg, t >= 2 s", "R", 0), ("Median error", "R", 1),
                             ("Mean error, stair groups scored from t >= 0 (secondary)", "R_start0", 0)):
        L += ["", f"== {title} ==", "estimator".ljust(10) + "".join(g.rjust(8) for g in gr)]
        for lab in ("X", "X-w0", "LIN", "AO-hip", "AO-fused"):
            L.append(lab.ljust(10) + "".join(f"{np.nanmean(val(lab, g, key, stat)):8.2f}" for g in gr))
    L += ["", "Per-subject overall (X / AO-hip / AO-fused / LIN / X-w0):"]
    for s in G.SUBJ:
        L.append(f"  {s}: " + " / ".join(f"{per[l][s]['R']['ALL'][0]:.2f}" for l in ("X", "AO-hip", "AO-fused", "LIN", "X-w0")))
    L.append(f"VERDICTS: { {n.split(':')[0]: t['supported'] for n, t in T.items()} }")
    txt = "\n".join(L); print(txt); open(f"{OUT}/report.txt", "w").write(txt + "\n")
    json.dump(T, open(f"{OUT}/verdicts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
