"""R2 gait: per-split (nested) learning-rate selection (PREREGISTRATION_17 R2 + Addendum B).
For each split s and each tuned model the lr is the grid value with the lowest final-epoch validation MSE (result.json val_mse_final) on that split's own validation subjects (disjoint from its test subjects).
Grids: RTRBM and W'=0: cohort 1 {0.1, 0.3} (Addendum B), cohort 2 {0.03, 0.1, 0.3}; MLP-AE / GRU-AE both cohorts {1e-3, 3e-3}. PCA (both) and Stats have no lr.
Headline families are recomputed on the selected models with the subject-level inference of rv_gait_analysis.py and compared with the fixed-protocol result (out/gait_main.json).
Writes out/gait_nested.txt / .json"""
import os, sys, json
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from rv_stats import Appearances, subject_diffs, subject_inference, split_level_cluster_bootstrap, holm
CACHE = "experiments/tmlr_review/cache"; OUT = "experiments/tmlr_review/out"
OLDD = {"c1": "experiments/signfix_rerun/imu", "c2": "experiments/signfix_rerun/imu_bai"}; NEWD = {"c1": "experiments/tmlr_review/runs/c1", "c2": "experiments/tmlr_review/runs/c2"}
SEEDS_BY = {"c1": list(range(11, 21)), "c2": list(range(1, 11))}; PROBES = ("lin", "rf")
# (cache key fmt, result dir fmt) for every grid value
GRID = {
    "c1": {"canon_wp1": {0.1: ("canon_wp1_s{s}", f"{OLDD['c1']}/canon_wp1_s{{s}}"), 0.3: ("canon_wp1_s{s}_lr0.3", f"{NEWD['c1']}/canon_wp1_s{{s}}_lr0.3")},
           "w0": {0.1: ("w0_s{s}", f"{OLDD['c1']}/w0_s{{s}}"), 0.3: ("w0_s{s}_lr0.3", f"{NEWD['c1']}/w0_s{{s}}_lr0.3")}},
    "c2": {"canon_wp1": {0.03: ("canon_wp1@lr0.03_s{s}", f"{OLDD['c2']}/canon_wp1_s{{s}}_lr0.03"), 0.1: ("canon_wp1@lr0.1_s{s}", f"{OLDD['c2']}/canon_wp1_s{{s}}_lr0.1"), 0.3: ("canon_wp1_s{s}", f"{OLDD['c2']}/canon_wp1_s{{s}}")},
           "w0": {0.03: ("w0@lr0.03_s{s}", f"{OLDD['c2']}/w0_s{{s}}_lr0.03"), 0.1: ("w0@lr0.1_s{s}", f"{OLDD['c2']}/w0_s{{s}}_lr0.1"), 0.3: ("w0_s{s}", f"{OLDD['c2']}/w0_s{{s}}")}}}
for c in GRID:
    for m in ("mlp_ae", "gru_ae"):
        GRID[c][m] = {1e-3: (m + "_s{s}", f"{OLDD[c]}/{m}_s{{s}}"), 3e-3: (m + "_s{s}_lr0.003", f"{NEWD[c]}/{m}_s{{s}}_lr0.003")}
FIXED = ["pca_frame", "pca_win", "stats"]
NAME = {"canon_wp1": "RTRBM", "w0": "RTRBM W'=0", "pca_frame": "PCA frame", "pca_win": "PCA window", "mlp_ae": "MLP-AE", "gru_ae": "GRU-AE", "stats": "Stats"}
lines = []
def P(*a):
    lines.append(" ".join(str(x) for x in a)); print(lines[-1])
fixed_res = json.load(open(f"{OUT}/gait_main.json")); res = {}
allp = []
for c, cname in (("c1", "Cohort 1 (splits 11-20)"), ("c2", "Cohort 2 (splits 1-10)")):
    if c not in os.environ.get("COHORTS", "c1,c2").split(","): continue  # COHORTS=c2 only for a partial dry run (outputs then go to *_partial files)
    S = SEEDS_BY[c]; P("=" * 100); P(cname)
    sel, tab = {}, {}
    for m, g in GRID[c].items():
        sel[m], tab[m] = {}, {}
        for s in S:
            v = {}
            for lr, (_, d) in g.items():
                r = json.load(open(d.format(s=s) + "/result.json")); v[lr] = float(r["val_mse_final"]) if np.isfinite(r["val_mse_final"]) and not r.get("diverged") else np.inf
            tab[m][s] = v; sel[m][s] = min(v, key=v.get)
        cnt = {lr: sum(sel[m][s] == lr for s in S) for lr in g}
        P(f"  {NAME[m]:11s} selected lr counts {cnt}; mean final val MSE by lr " + ", ".join(f"{lr}: {np.mean([tab[m][s][lr] for s in S]):.4g}" for lr in g))
        P("      per split: " + " ".join(f"s{s}->{sel[m][s]}" for s in S))
    def key(m, s): return (GRID[c][m][sel[m][s]][0] if m in GRID[c] else f"{m}_s{{s}}").format(s=s)
    ref = {s: np.load(f"{CACHE}/{c}/{key('canon_wp1', s)}.npz")["te_subj"] for s in S}
    def app(m, pr):
        n, cor = {}, {}
        for s in S:
            z = np.load(f"{CACHE}/{c}/{key(m, s)}.npz"); assert np.array_equal(z["te_subj"], ref[s]), (c, m, s)
            u = np.unique(z["te_subj"]); n[s] = {int(j): int((z["te_subj"] == j).sum()) for j in u}; cor[s] = {int(j): int(z["correct_" + pr][z["te_subj"] == j].sum()) for j in u}
        return Appearances(n, cor)
    A = {(m, pr): app(m, pr) for m in list(GRID[c]) + FIXED for pr in PROBES}
    P("\n  split-level mean accuracy, fixed protocol (paper lr) -> per-split selected lr")
    fixkey = {"canon_wp1": ("canon_wp1_s{s}"), "w0": "w0_s{s}", "mlp_ae": "mlp_ae_s{s}", "gru_ae": "gru_ae_s{s}"}
    for m in list(GRID[c]):
        for pr in PROBES:
            a = np.mean([np.load(f"{CACHE}/{c}/{fixkey[m].format(s=s)}.npz")["correct_" + pr].mean() for s in S]); b = np.mean([np.load(f"{CACHE}/{c}/{key(m, s)}.npz")["correct_" + pr].mean() for s in S])
            P(f"    {NAME[m]:11s} {pr:3s} fixed {a:.3f}  selected {b:.3f}")
    res[c] = {"selected": {m: {str(s): sel[m][s] for s in S} for m in sel}, "families": {}}
    old = fixed_res[c]["families"]
    def fam(tag, title, contrasts, oldkey):
        rows = []
        for lab, a, b in contrasts:
            cl, d = subject_diffs(a, b); inf = subject_inference(d); sl = split_level_cluster_bootstrap(a, b); rows.append((lab, inf, sl))
        adj = holm([r[1]["p"] for r in rows]); P(f"\n  {title}")
        for i, ((lab, inf, sl), ah) in enumerate(zip(rows, adj)):
            o = old[oldkey][i] if oldkey else None; note = ""
            if o:
                so, sn = o["holm"] < .05, ah < .05; note = f" | fixed: {o['subject']['mean']:+.3f} Holm={o['holm']:.3g}" + (" SIGN CHANGED" if np.sign(o['subject']['mean']) != np.sign(inf['mean']) else "") + (" SIGNIFICANCE CHANGED" if so != sn else "")
            P(f"     {lab:28s} subject-level {inf['mean']:+.3f} CI[{inf['lo']:+.3f},{inf['hi']:+.3f}] perm p={inf['p']:.4g} Holm={ah:.4g}{note}")
        res[c]["families"][tag] = [dict(label=lab, subject=inf, split=sl, holm=float(ah)) for (lab, inf, sl), ah in zip(rows, adj)]
        return rows
    for pr in PROBES:
        fam(f"RTRBM_vs_learned_{pr}", f"(i) selected RTRBM minus learned baselines, probe {pr} (Holm over 4)", [(f"RTRBM - {NAME[m]}", A[("canon_wp1", pr)], A[(m, pr)]) for m in ("pca_frame", "pca_win", "mlp_ae", "gru_ae")], f"RTRBM_vs_learned_baselines_{pr}")
    fam("RTRBM_vs_W0", "(ii) selected RTRBM minus selected W'=0 (Holm over 2 probes)", [(f"RTRBM - W'=0 [{pr}]", A[("canon_wp1", pr)], A[("w0", pr)]) for pr in PROBES], "RTRBM_vs_W0")
    rows = fam("Stats_vs_RTRBM", "(iii) Stats minus selected RTRBM (Holm shown over this cohort's 2 probes; paper-level over 4 cells below)", [(f"Stats - RTRBM [{pr}]", A[("stats", pr)], A[("canon_wp1", pr)]) for pr in PROBES], "Stats_vs_RTRBM_unadjusted")
    allp += [r[1]["p"] for r in rows]
PART = "" if os.environ.get("COHORTS", "c1,c2") == "c1,c2" else "_partial"
adj = holm(allp); P("\n(iii) Stats minus selected RTRBM, Holm over the four cohort x probe cells: " + ", ".join(f"{lab}: p={p:.4g} Holm={a:.4g}" for lab, p, a in zip(["c1-lin", "c1-rf", "c2-lin", "c2-rf"], allp, adj)))
res["stats_vs_rtrbm_holm4"] = [float(a) for a in adj]
json.dump(res, open(f"{OUT}/gait_nested{PART}.json", "w"), indent=1, default=float); open(f"{OUT}/gait_nested{PART}.txt", "w").write("\n".join(lines))
