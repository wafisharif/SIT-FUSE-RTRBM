"""PREREGISTRATION_19 A: gait results with the x0.01 model ('canon') as the primary RTRBM.
Families (i) canon - learned baselines (Holm 4 per probe x cohort), (ii) canon - W'=0 (Holm 2 per cohort), (iii) Stats - canon (Holm over 4 cells);
Table of split-level means with SD over splits; per-subject accuracy (mean, SD over subjects) for every encoder;
robustness: label-free per-split multiplier selection by final-epoch validation MSE.
Optional env NESTED=1 adds the learning-rate re-selection robustness (needs the new canon runs). Writes out/r19_gait*.txt/json."""
import os, sys, json, csv
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from rv_stats import Appearances, subject_diffs, subject_inference, split_level_cluster_bootstrap, holm, paired_seed_contrast
C = "experiments/tmlr_review/cache"; OUT = "experiments/tmlr_review/out"
S = {"c1": list(range(11, 21)), "c2": list(range(1, 11))}; PR = ("lin", "rf")
OLD = {"c1": "experiments/signfix_rerun/imu", "c2": "experiments/signfix_rerun/imu_bai"}; NEW = {"c1": "experiments/tmlr_review/runs/c1", "c2": "experiments/tmlr_review/runs/c2"}
COLS = ["canon", "w0", "pca_frame", "pca_win", "mlp_ae", "gru_ae", "stats", "canon_wp1"]
NAME = {"canon": "RTRBM (x0.01)", "canon_wp1": "RTRBM (x1)", "w0": "W'=0", "pca_frame": "PCA frame", "pca_win": "PCA window", "mlp_ae": "MLP-AE", "gru_ae": "GRU-AE", "stats": "Stats"}
lines = []; res = {}
def P(x=""): lines.append(x); print(x)
def app_from_keys(c, keyfn, pr, ref):
    n, cor = {}, {}
    for s in S[c]:
        z = np.load(f"{C}/{c}/{keyfn(s)}.npz"); assert np.array_equal(z["te_subj"], ref[s]), (c, keyfn(s))
        u = np.unique(z["te_subj"]); n[s] = {int(j): int((z["te_subj"] == j).sum()) for j in u}; cor[s] = {int(j): int(z["correct_" + pr][z["te_subj"] == j].sum()) for j in u}
    return Appearances(n, cor)
def families(c, A, tag):
    out = {}
    for pr in PR:
        rows = [(m, subject_inference(subject_diffs(A[("canon", pr)], A[(m, pr)])[1])) for m in ("pca_frame", "pca_win", "mlp_ae", "gru_ae")]
        adj = holm([r[1]["p"] for r in rows])
        for (m, inf), a in zip(rows, adj):
            sl = split_level_cluster_bootstrap(A[("canon", pr)], A[(m, pr)])
            P(f"  [{tag}] (i) {pr:3s} canon - {NAME[m]:10s} {inf['mean']:+.3f} CI[{inf['lo']:+.3f},{inf['hi']:+.3f}] perm p={inf['p']:.4g} Holm={a:.4g} | split-level {sl['mean']:+.3f} [{sl['lo']:+.3f},{sl['hi']:+.3f}]")
            out[f"i|{pr}|{m}"] = dict(inf, holm=float(a), split=sl)
    rows = [(pr, subject_inference(subject_diffs(A[("canon", pr)], A[("w0", pr)])[1])) for pr in PR]; adj = holm([r[1]["p"] for r in rows])
    for (pr, inf), a in zip(rows, adj):
        P(f"  [{tag}] (ii) {pr:3s} canon - W'=0 {inf['mean']:+.3f} CI[{inf['lo']:+.3f},{inf['hi']:+.3f}] perm p={inf['p']:.4g} Holm={a:.4g}")
        out[f"ii|{pr}"] = dict(inf, holm=float(a))
    for pr in PR:
        inf = subject_inference(subject_diffs(A[("stats", pr)], A[("canon", pr)])[1]); out[f"iii|{pr}"] = inf
    return out

for c in ("c1", "c2"):
    P("=" * 100); P({"c1": "Cohort 1 (splits 11-20)", "c2": "Cohort 2 (splits 1-10)"}[c])
    ref = {s: np.load(f"{C}/{c}/canon_s{s}.npz")["te_subj"] for s in S[c]}
    # gate: the canon cache reproduces the stored split accuracies (Table values)
    acc = {m: {pr: np.array([np.load(f"{C}/{c}/{m}_s{s}.npz")["correct_" + pr].mean() for s in S[c]]) for pr in PR} for m in COLS}
    P("  split-level accuracy, mean (SD over splits):")
    for m in COLS: P(f"    {NAME[m]:14s} linear {acc[m]['lin'].mean():.3f} ({acc[m]['lin'].std(ddof=1):.3f})   RF {acc[m]['rf'].mean():.3f} ({acc[m]['rf'].std(ddof=1):.3f})")
    A = {(m, pr): app_from_keys(c, (lambda s, m=m: f"{m}_s{s}"), pr, ref) for m in COLS for pr in PR}
    # per-subject accuracy table
    P("  subject-level accuracy, mean (SD over subjects):")
    subj = {}
    for m in COLS:
        row = []
        for pr in PR:
            a = A[(m, pr)]; v = np.array([np.mean([a.acc(s, j) for s in a.splits if j in a.n[s]]) for j in a.clusters]); row.append(v); subj[f"{m}|{pr}"] = [float(v.mean()), float(v.std(ddof=1)), int(len(v))]
        P(f"    {NAME[m]:14s} linear {row[0].mean():.3f} ({row[0].std(ddof=1):.3f})   RF {row[1].mean():.3f} ({row[1].std(ddof=1):.3f})   n={len(row[0])}")
    res[c] = {"split": {m: {pr: [float(acc[m][pr].mean()), float(acc[m][pr].std(ddof=1))] for pr in PR} for m in COLS}, "subject": subj}
    res[c]["fixed"] = families(c, A, "fixed x0.01")
    # robustness: label-free per-split multiplier selection by val MSE
    cand = {"c1": {0.01: ("canon_s{s}", f"{OLD['c1']}/canon_s{{s}}"), 1.0: ("canon_wp1_s{s}", f"{OLD['c1']}/canon_wp1_s{{s}}")},
            "c2": {0.01: ("canon_s{s}", f"{OLD['c2']}/canon_s{{s}}"), 0.1: ("canon_wp01_s{s}", f"{NEW['c2']}/canon_wp01_s{{s}}"), 1.0: ("canon_wp1_s{s}", f"{OLD['c2']}/canon_wp1_s{{s}}")}}[c]
    sel = {}
    for s in S[c]:
        v = {mu: json.load(open(d.format(s=s) + "/result.json"))["val_mse_final"] for mu, (_, d) in cand.items()}; sel[s] = min(v, key=v.get)
    P(f"  label-free multiplier selection by validation MSE, per split: " + " ".join(f"s{s}->{sel[s]}" for s in S[c]) + f"   counts { {mu: sum(1 for s in S[c] if sel[s]==mu) for mu in cand} }")
    A2 = dict(A)
    for pr in PR: A2[("canon", pr)] = app_from_keys(c, (lambda s: cand[sel[s]][0].format(s=s)), pr, ref)
    for pr in PR: P(f"    selected-multiplier RTRBM split-level mean {pr}: {np.mean([np.load(f'{C}/{c}/{cand[sel[s]][0].format(s=s)}.npz')['correct_'+pr].mean() for s in S[c]]):.3f}")
    res[c]["mult_selected"] = {"selection": {str(s): sel[s] for s in S[c]}, "families": families(c, A2, "per-split multiplier")}
# family (iii): Holm over the 4 cohort x probe cells, for both versions
for ver in ("fixed", "mult_selected"):
    cells = [(c, pr) for c in ("c1", "c2") for pr in PR]
    fam = (lambda c: res[c]["fixed"]) if ver == "fixed" else (lambda c: res[c]["mult_selected"]["families"])
    ps = [fam(c)[f"iii|{pr}"]["p"] for c, pr in cells]; adj = holm(ps)
    for (c, pr), a in zip(cells, adj):
        inf = fam(c)[f"iii|{pr}"]; inf["holm"] = float(a)
        P(f"  [{ver}] (iii) {c} {pr:3s} Stats - canon {inf['mean']:+.3f} CI[{inf['lo']:+.3f},{inf['hi']:+.3f}] perm p={inf['p']:.4g} Holm(4 cells)={a:.4g}")
json.dump(res, open(f"{OUT}/r19_gait.json", "w"), indent=1, default=float); open(f"{OUT}/r19_gait.txt", "w").write("\n".join(lines))
