"""Reproduction gate + tables + summaries for PREREGISTRATION_15."""
import csv, json, sys
import numpy as np
sys.path.insert(0, ".")
import cm_rep_data as D

R = [json.load(open(f"table15/s{s}.json")) for s in range(1, 11)]
H21 = json.load(open("h21.json"))
REP = json.load(open("rep_h21subj.json"))
L = []
def p(*a):
    L.append(" ".join(str(x) for x in a)); print(L[-1])

# ---- reproduction gate
g1_r2 = g1_mae = g2 = 0.0
for r in R:
    h = H21[str(r["seed"])]["emb"]
    for m in ("canon_wp1", "w0"):
        g1_r2 = max(g1_r2, abs(r["orig_pooled"][m]["r2"] - h[m + ":last"]["all_r2"]))
        g1_mae = max(g1_mae, abs(r["orig_pooled"][m]["mae_deg"] - h[m + ":last"]["all_mae"]))
        rep = REP[str(r["seed"])]
        for i, sid in enumerate(rep["ids"]):
            mine = sum(r["new"][m][D.NEW[sid - 100]]["sse"])
            g2 = max(g2, abs(mine - rep["sse"][m][i]) / rep["sse"][m][i])
p("REPRODUCTION GATE")
p(f"  original cohort vs h21.json: max |dR2| = {g1_r2:.2e}, max |d mean wrapped error (deg)| = {g1_mae:.2e}  (pre-registered tolerance 1e-6)")
p(f"  new cohort vs rep_h21subj.json: max relative |dSSE| = {g2:.2e}  (tolerance 1e-6)")
gate = g1_r2 <= 1e-6 and g1_mae <= 1e-6 and g2 <= 1e-6
p("  GATE", "PASSED" if gate else "FAILED (see numbers; tolerance exceeded)")

def rows(cohort):
    out = []
    for r in R:
        for s in sorted(r[cohort]["canon_wp1"]):
            a, b = r[cohort]["canon_wp1"][s], r[cohort]["w0"][s]
            out.append(dict(cohort=cohort, seed=r["seed"], subject=s, n=a["n"],
                            r2_rec=a["r2"], r2_w0=b["r2"], r2_gain=a["r2"] - b["r2"],
                            mae_rec=a["mae_deg"], mae_w0=b["mae_deg"], mae_gain=b["mae_deg"] - a["mae_deg"],
                            med_rec=a["med_deg"], med_w0=b["med_deg"], med_gain=b["med_deg"] - a["med_deg"],
                            rmse_rec=a["rmse_deg"], rmse_w0=b["rmse_deg"], rmse_gain=b["rmse_deg"] - a["rmse_deg"]))
    return out
T = {c: rows(c) for c in ("orig", "new")}
for c, name in (("orig", "table15_original_subjects.csv"), ("new", "table15_new_subjects.csv")):
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(T[c][0].keys())); w.writeheader()
        for row in T[c]:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})

def boot(cells, B=4000, seed=0):
    """cells: dict (seed, subject) -> value. two-way cluster bootstrap over seeds and subjects (crossed designs only)."""
    rng = np.random.default_rng(seed)
    seeds = sorted({k[0] for k in cells}); subs = sorted({k[1] for k in cells})
    M = np.array([[cells.get((a, b), np.nan) for b in subs] for a in seeds])
    out = []
    for _ in range(B):
        i = rng.integers(0, len(seeds), len(seeds)); j = rng.integers(0, len(subs), len(subs))
        out.append(np.nanmean(M[np.ix_(i, j)]))
    return np.percentile(out, [2.5, 97.5])

def boot_1way(vals_by_cluster, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    ks = list(vals_by_cluster); out = []
    for _ in range(B):
        pick = rng.integers(0, len(ks), len(ks))
        out.append(np.mean([vals_by_cluster[ks[i]] for i in pick]))
    return np.percentile(out, [2.5, 97.5])

for c, label in (("new", "NEW SUBJECTS AB15-AB30 (13 subjects x 10 seeds = 130 cells)"), ("orig", "ORIGINAL TEST SUBJECTS (2 per seed; 20 cells)")):
    p(f"\n=== {label} ===")
    d = T[c]
    pooled = {m: (np.mean([r[c + "_pooled"][m]["r2"] for r in R]), np.mean([r[c + "_pooled"][m]["mae_deg"] for r in R])) for m in ("canon_wp1", "w0")}
    p(f"pooled per-seed (H21 definition), mean of 10 seeds: recurrent R2 {pooled['canon_wp1'][0]:.4f} / wrapped error {pooled['canon_wp1'][1]:.2f} deg ({pooled['canon_wp1'][1]/3.6:.2f}% of cycle);  W'=0 R2 {pooled['w0'][0]:.4f} / {pooled['w0'][1]:.2f} deg ({pooled['w0'][1]/3.6:.2f}%)")
    pg = [r[c + "_pooled"]["canon_wp1"]["r2"] - r[c + "_pooled"]["w0"]["r2"] for r in R]
    pm = [r[c + "_pooled"]["w0"]["mae_deg"] - r[c + "_pooled"]["canon_wp1"]["mae_deg"] for r in R]
    p(f"  pooled gain per seed: R2 {np.round(pg,4).tolist()}; wrapped error reduction (deg) {np.round(pm,2).tolist()}")
    p(f"  seeds with positive pooled gain: R2 {sum(x>0 for x in pg)}/10, wrapped error {sum(x>0 for x in pm)}/10")
    for key, nm, unit in (("r2_gain", "R2 gain", ""), ("mae_gain", "wrapped mean-error reduction", " deg"), ("med_gain", "wrapped median-error reduction", " deg")):
        v = np.array([x[key] for x in d])
        cells = {(x["seed"], x["subject"]): x[key] for x in d}
        if c == "new":
            lo, hi = boot(cells)
        else:  # not crossed: cluster over seeds
            by = {}
            for x in d: by.setdefault(x["seed"], []).append(x[key])
            lo, hi = boot_1way({k: np.mean(vv) for k, vv in by.items()})
        p(f"  cell-level {nm}: mean {v.mean():+.4f}{unit} [95% bootstrap {lo:+.4f}, {hi:+.4f}], positive in {int((v>0).sum())}/{len(v)} cells, min {v.min():+.4f}, max {v.max():+.4f}")
    p(f"  mean absolute scores over cells: R2 recurrent {np.mean([x['r2_rec'] for x in d]):.4f}, W'=0 {np.mean([x['r2_w0'] for x in d]):.4f}; mean wrapped error recurrent {np.mean([x['mae_rec'] for x in d]):.2f} deg, W'=0 {np.mean([x['mae_w0'] for x in d]):.2f} deg")
    subs = sorted({x["subject"] for x in d})
    p("  per subject (mean over the seeds in which it is a test subject):")
    p("    subject  seeds  R2_rec  R2_w0   dR2    err_rec err_w0  d_err(deg)  cells_pos(R2)")
    sub_gain = []
    for s in subs:
        e = [x for x in d if x["subject"] == s]
        sub_gain.append(np.mean([x["r2_gain"] for x in e]))
        p(f"    {s:7s} {len(e):5d}  {np.mean([x['r2_rec'] for x in e]):.3f}  {np.mean([x['r2_w0'] for x in e]):.3f}  {np.mean([x['r2_gain'] for x in e]):+.3f}  {np.mean([x['mae_rec'] for x in e]):6.2f}  {np.mean([x['mae_w0'] for x in e]):6.2f}  {np.mean([x['mae_gain'] for x in e]):+6.2f}     {sum(x['r2_gain']>0 for x in e)}/{len(e)}")
    sg = np.array(sub_gain)
    p(f"  subjects with positive mean R2 gain: {int((sg>0).sum())}/{len(sg)}; SD of subject means {sg.std(ddof=1):.4f}")
    byseed = [np.mean([x["r2_gain"] for x in d if x["seed"] == s]) for s in range(1, 11)]
    p(f"  seed means of the R2 gain: {np.round(byseed,4).tolist()}  (SD across seeds {np.std(byseed, ddof=1):.4f})")
    if c == "new":
        M = np.array([[next(x["r2_gain"] for x in d if x["seed"] == s and x["subject"] == sj) for sj in subs] for s in range(1, 11)])
        p("  R2 gain matrix (rows = seeds 1-10, columns = " + ", ".join(subs) + "):")
        for s in range(10):
            p("    s%-2d " % (s + 1) + " ".join(f"{v:+.3f}" for v in M[s]))
        p(f"  variance split of the R2 gain (cells): total SD {M.std(ddof=1):.4f}; SD of subject means {M.mean(0).std(ddof=1):.4f}; SD of seed means {M.mean(1).std(ddof=1):.4f}; residual SD (subject x seed) {np.std(M - M.mean(0) - M.mean(1)[:, None] + M.mean(), ddof=1):.4f}")
open("table15_report.txt", "w").write("\n".join(L))
json.dump({"gate_passed": bool(gate), "g1_r2": g1_r2, "g1_mae": g1_mae, "g2": g2}, open("table15_gate.json", "w"))

# ---- post hoc robustness (labelled as such; not pre-registered): leave-one-subject-out on the new cohort
d = T["new"]; subs = sorted({x["subject"] for x in d})
loo = {s: np.mean([x["r2_gain"] for x in d if x["subject"] != s]) for s in subs}
loo_m = {s: np.mean([x["mae_gain"] for x in d if x["subject"] != s]) for s in subs}
p("\nPOST HOC leave-one-subject-out, new cohort: mean R2 gain ranges %+.4f (leaving out %s) to %+.4f (leaving out %s); mean wrapped-error reduction %+.2f to %+.2f deg" % (
    min(loo.values()), min(loo, key=loo.get), max(loo.values()), max(loo, key=loo.get), min(loo_m.values()), max(loo_m.values())))
p("  without AB15: R2 gain %+.4f, wrapped-error reduction %+.2f deg, cells positive %d/%d" % (loo["AB15"], loo_m["AB15"], sum(x["r2_gain"] > 0 for x in d if x["subject"] != "AB15"), sum(1 for x in d if x["subject"] != "AB15")))
open("table15_report.txt", "w").write("\n".join(L))

# ---- paper-aligned metrics (PREREGISTRATION_15 Addendum A): spatial MAE / RMSE in percent of the cycle, Wilcoxon signed-rank
from scipy.stats import wilcoxon
p("\n=== PAPER-ALIGNED METRICS (Tang et al. 2024): spatial error as percent of the gait cycle (degrees / 3.6) ===")
W = {}
for c, label in (("new", "NEW SUBJECTS"), ("orig", "ORIGINAL TEST SUBJECTS")):
    pr = lambda m, k: np.array([r[c + "_pooled"][m][k] for r in R])
    rec_mae, w0_mae = pr("canon_wp1", "mae_deg") / 3.6, pr("w0", "mae_deg") / 3.6
    rec_rmse, w0_rmse = pr("canon_wp1", "rmse_deg") / 3.6, pr("w0", "rmse_deg") / 3.6
    rec_r2, w0_r2 = pr("canon_wp1", "r2"), pr("w0", "r2")
    p(f"{label} (pooled per seed, mean of 10 seeds): spatial MAE recurrent {rec_mae.mean():.2f}% vs W'=0 {w0_mae.mean():.2f}%;  spatial RMSE recurrent {rec_rmse.mean():.2f}% vs W'=0 {w0_rmse.mean():.2f}%")
    d = T[c]; subs = sorted({x["subject"] for x in d})
    def sm(key): return np.array([np.mean([x[key] for x in d if x["subject"] == s]) for s in subs])
    tests = {
        "R2 (seeds)": (rec_r2, w0_r2, True), "sMAE (seeds)": (rec_mae, w0_mae, False), "sRMSE (seeds)": (rec_rmse, w0_rmse, False),
        "R2 (subjects)": (sm("r2_rec"), sm("r2_w0"), True), "sMAE (subjects)": (sm("mae_rec") / 3.6, sm("mae_w0") / 3.6, False), "sRMSE (subjects)": (sm("rmse_rec") / 3.6, sm("rmse_w0") / 3.6, False)}
    for k, (a, b, higher) in tests.items():
        better = int(((a > b) if higher else (a < b)).sum())
        pv = wilcoxon(a, b).pvalue
        W[f"{c}|{k}"] = dict(n=len(a), better=better, p=float(pv), p_bonf6=float(min(1, pv * 6)))
        p(f"  Wilcoxon signed-rank {k:17s} n={len(a):2d}: recurrent better in {better}/{len(a)}; two-sided p = {pv:.4g} (x6 Bonferroni: {min(1, pv*6):.4g})")
    pm = lambda key: np.array([np.mean([x[key] for x in d if x["seed"] == sd]) for sd in range(1, 11)])
    p(f"  sRMSE reduction by subject (percent of cycle, mean over seeds): " + ", ".join(f"{s} {g:+.2f}" for s, g in zip(subs, sm("rmse_w0") / 3.6 - sm("rmse_rec") / 3.6)))
json.dump(W, open("table15_wilcoxon.json", "w"), indent=1)
open("table15_report.txt", "w").write("\n".join(L))
