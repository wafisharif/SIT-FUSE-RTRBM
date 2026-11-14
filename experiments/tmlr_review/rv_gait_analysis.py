"""Table 4 reproduction (gate), embedding dimensions (R4) and subject-level inference (R3) for the two gait cohorts.
Reads the probe cache built by rv_gait_cache.py. Writes experiments/tmlr_review/out/gait_main.txt, gait_main.json, per_subject_{c1,c2}.csv."""
import os, sys, json, csv
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from rv_stats import Appearances, subject_diffs, subject_inference, split_level_cluster_bootstrap, holm, paired_seed_contrast
CACHE = "experiments/tmlr_review/cache"; OUT = "experiments/tmlr_review/out"; os.makedirs(OUT, exist_ok=True)
SEEDS_BY = {"c1": list(range(11, 21)), "c2": list(range(1, 11))}
if os.environ.get("C1_EXPLORATION"): SEEDS_BY["c1"] = list(range(1, 11))
SEEDS = None; PROBES = ("lin", "rf")
COLS = ["canon_wp1", "w0", "pca_frame", "pca_win", "mlp_ae", "gru_ae", "stats"]
NAME = {"canon_wp1": "RTRBM", "w0": "RTRBM W'=0", "pca_frame": "PCA frame", "pca_win": "PCA window", "mlp_ae": "MLP-AE", "gru_ae": "GRU-AE", "stats": "Stats", "canon": "RTRBM 0.01x"}
PAPER = {  # Table 4 of the submitted main.tex
    ("c1", "lin"): [.514, .470, .504, .465, .503, .497, .730], ("c1", "rf"): [.577, .515, .456, .515, .463, .466, .649],
    ("c2", "lin"): [.529, .518, .437, .455, .446, .500, .567], ("c2", "rf"): [.610, .591, .413, .559, .498, .479, .649]}
lines = []
def P(*a):
    lines.append(" ".join(str(x) for x in a)); print(lines[-1])


def load(c, key):  # uses global SEEDS indirectly through key
    return np.load(f"{CACHE}/{c}/{key}.npz")


def appearances(c, model, probe, key_fmt="{m}_s{s}", ref_subj=None):
    n, cor = {}, {}
    for s in SEEDS:
        z = load(c, key_fmt.format(m=model, s=s)); subj = z["te_subj"]; ok = z["correct_" + probe]
        if ref_subj is not None: assert np.array_equal(ref_subj[s], subj), (c, model, s)
        u = np.unique(subj); n[s] = {int(j): int((subj == j).sum()) for j in u}; cor[s] = {int(j): int(ok[subj == j].sum()) for j in u}
    return Appearances(n, cor)


def split_acc(c, model, probe, key_fmt="{m}_s{s}"):
    return np.array([load(c, key_fmt.format(m=model, s=s))["correct_" + probe].mean() for s in SEEDS])


out = {}
TAG = "_c1explor" if os.environ.get("C1_EXPLORATION") else ""
for c, cname in (("c1", "Cohort 1 (57 subjects, 66 channels)"), ("c2", "Cohort 2 (14 subjects, 18 channels)")):
    SEEDS = SEEDS_BY[c]
    P("=" * 110); P(cname + f"  splits {SEEDS[0]}-{SEEDS[-1]}")
    ref = {s: load(c, f"canon_wp1_s{s}")["te_subj"] for s in SEEDS}
    # --- gate 1: Table 4 reproduction
    P("\n[Gate] Table 4 reproduced from stored embeddings (mean over 10 splits of split-level accuracy)")
    mism = 0
    for pr in PROBES:
        mine = [split_acc(c, m, pr).mean() for m in COLS]; paper = PAPER[(c, pr)]
        P(f"  {pr:3s} " + "  ".join(f"{NAME[m]}: {a:.3f} (paper {b:.3f})" for m, a, b in zip(COLS, mine, paper)))
        for m, a, b in zip(COLS, mine, paper):
            if round(a, 3) != b: mism += 1; P(f"      MISMATCH {NAME[m]} {pr}: recomputed {a:.4f} vs paper {b:.3f}")
    P(f"  Table 4 cells that do not match to 3 decimals: {mism} of 14")
    out[c] = {"table4_mismatch": mism}
    # --- dimensions (R4)
    dims = {m: int(load(c, f"{m}_s1")["dim"]) for m in COLS + ["canon"]}
    P("\n[R4] embedding dimension per model (read from the stored arrays): " + ", ".join(f"{NAME[m]} {d}" for m, d in dims.items()))
    out[c]["dims"] = dims
    # --- seed-level paired contrasts (the paper's inference)
    P("\n[Paper-style] paired over the 10 splits (mean diff, bootstrap CI over splits, paired t p) RTRBM minus X")
    for pr in PROBES:
        for m in COLS[1:]:
            r = paired_seed_contrast(split_acc(c, "canon_wp1", pr), split_acc(c, m, pr)); P(f"  {pr:3s} RTRBM - {NAME[m]:11s}: {r[0]:+.3f} CI[{r[1]:+.3f},{r[2]:+.3f}] p={r[3]:.3g}")
    # --- subject-level
    A = {(m, pr): appearances(c, m, pr, ref_subj=ref) for m in COLS + ["canon"] for pr in PROBES}
    subs = A[("canon_wp1", "lin")].clusters
    P(f"\n[R3] subjects that appear in at least one test set: {len(subs)}; appearances per subject: min {min(sum(j in A[('canon_wp1','lin')].n[s] for s in SEEDS) for j in subs)}, max {max(sum(j in A[('canon_wp1','lin')].n[s] for s in SEEDS) for j in subs)}")
    # per-subject table
    rows = []
    for j in subs:
        row = {"subject": j, "appearances": sum(j in A[("canon_wp1", "lin")].n[s] for s in SEEDS)}
        for m in COLS + ["canon"]:
            for pr in PROBES:
                a = A[(m, pr)]; row[f"{m}_{pr}"] = round(float(np.mean([a.acc(s, j) for s in SEEDS if j in a.n[s]])), 4)
        rows.append(row)
    with open(f"{OUT}/per_subject_{c}{TAG}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def fam(title, contrasts):
        """contrasts: list of (label, Aobj, Bobj). Holm over the list."""
        res = []
        for lab, a, b in contrasts:
            cl, d = subject_diffs(a, b); inf = subject_inference(d); sl = split_level_cluster_bootstrap(a, b); res.append((lab, inf, sl))
        adj = holm([r[1]["p"] for r in res]); P(f"  {title}")
        for (lab, inf, sl), ah in zip(res, adj):
            P(f"     {lab:28s} subject-level {inf['mean']:+.3f} CI[{inf['lo']:+.3f},{inf['hi']:+.3f}] perm p={inf['p']:.4g} Holm={ah:.4g} | positive in {inf['share_pos']*100:.0f}% of {inf['n']} subjects | split-level {sl['mean']:+.3f} CI[{sl['lo']:+.3f},{sl['hi']:+.3f}]")
        return [dict(label=lab, subject=inf, split=sl, holm=float(ah)) for (lab, inf, sl), ah in zip(res, adj)]
    out[c]["families"] = {}
    for pr in PROBES:
        out[c]["families"][f"RTRBM_vs_learned_baselines_{pr}"] = fam(f"(i) RTRBM minus learned baselines, probe {pr} (Holm over 4)", [(f"RTRBM - {NAME[m]}", A[("canon_wp1", pr)], A[(m, pr)]) for m in ("pca_frame", "pca_win", "mlp_ae", "gru_ae")])
    out[c]["families"]["RTRBM_vs_W0"] = fam("(ii) RTRBM minus W'=0 (Holm over the 2 probes)", [(f"RTRBM - W'=0 [{pr}]", A[("canon_wp1", pr)], A[("w0", pr)]) for pr in PROBES])
    out[c]["families"]["Stats_vs_RTRBM_unadjusted"] = fam("(iii) Stats minus RTRBM, within this cohort (Holm here is over the 2 probes only; the paper-level family over 4 cohort x probe cells is applied in the summary below)", [(f"Stats - RTRBM [{pr}]", A[("stats", pr)], A[("canon_wp1", pr)]) for pr in PROBES])
    out[c]["families"]["RTRBM001_vs_W0"] = fam("(extra) RTRBM with the 0.01x multiplier minus W'=0 (Holm over 2 probes)", [(f"RTRBM0.01x - W'=0 [{pr}]", A[("canon", pr)], A[("w0", pr)]) for pr in PROBES])
# paper-level Holm for family (iii) over the four cohort x probe cells
ps = [out[c]["families"]["Stats_vs_RTRBM_unadjusted"][i]["subject"]["p"] for c in ("c1", "c2") for i in (0, 1)]
adj = holm(ps); P("\n(iii) Stats minus RTRBM, Holm over the four cohort x probe cells (as in the paper): " + ", ".join(f"{c}-{pr}: p={p:.4g} Holm={a:.4g}" for (c, pr), p, a in zip([(c, pr) for c in ('c1', 'c2') for pr in PROBES], ps, adj)))
out["stats_vs_rtrbm_holm4"] = [float(a) for a in adj]
json.dump(out, open(f"{OUT}/gait_main{TAG}.json", "w"), indent=1); open(f"{OUT}/gait_main{TAG}.txt", "w").write("\n".join(lines))
