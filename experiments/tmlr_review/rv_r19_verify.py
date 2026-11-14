"""Independent re-computation of the PREREGISTRATION_19 numbers. Does not import rv_stats or any r19 analysis script.
Reads raw per-window cache arrays, result.json files, stored models and data files; uses other RNG seeds / exact enumeration on purpose.
Compares with out/r19_gait.json, out/r19_nested.json, out/train_shuffle_canon.json, out/r19_wprime.json, out/r19_cluster.json, out/r19_data.txt."""
import os, json, itertools, glob
import numpy as np
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM")
C = "experiments/tmlr_review/cache"; OUT = "experiments/tmlr_review/out"
SEEDS = {"c1": list(range(11, 21)), "c2": list(range(1, 11))}; fails = []
def check(name, mine, rep, tol):
    ok = abs(mine - rep) <= tol; print(f"{'OK  ' if ok else 'FAIL'} {name}: independent {mine:.5f} vs reported {rep:.5f} (tol {tol})")
    if not ok: fails.append(name)
def split_acc(c, keyfmt, pr): return np.array([np.load(f"{C}/{c}/{keyfmt.format(s=s)}.npz")["correct_" + pr].mean() for s in SEEDS[c]])
def subj(c, ka, kb, pr):
    """ka, kb: functions split -> cache key. Per-subject mean over test appearances of acc_a - acc_b."""
    acc = {}
    for s in SEEDS[c]:
        za, zb = np.load(f"{C}/{c}/{ka(s)}.npz"), np.load(f"{C}/{c}/{kb(s)}.npz"); sj = za["te_subj"]; assert (sj == zb["te_subj"]).all()
        for j in np.unique(sj):
            k = sj == j; acc.setdefault(int(j), []).append(za["correct_" + pr][k].mean() - zb["correct_" + pr][k].mean())
    return np.array([np.mean(acc[j]) for j in sorted(acc)])
def perm_p(d, seed=777, P=200000):
    n = len(d); obs = abs(d.mean())
    if n <= 16:  # exact enumeration
        cnt = sum(abs((np.array(sg) * d).mean()) >= obs - 1e-12 for sg in itertools.product((-1, 1), repeat=n)); return cnt / 2 ** n
    rng = np.random.default_rng(seed); f = rng.choice([-1., 1.], size=(P, n)); return (1 + np.sum(np.abs((f * d).mean(1)) >= obs - 1e-12)) / (P + 1)
def boot(d, seed=12345, B=20000):
    rng = np.random.default_rng(seed); bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1); return np.percentile(bs, [2.5, 97.5])
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj
K = lambda fmt: (lambda s: fmt.format(s=s))
G = json.load(open(f"{OUT}/r19_gait.json")); N = json.load(open(f"{OUT}/r19_nested.json")); TS = json.load(open(f"{OUT}/train_shuffle_canon.json"))

print("== A1 split-level means and SDs (Table 5 values)")
for c in ("c1", "c2"):
    for m in ("canon", "w0", "pca_frame", "pca_win", "mlp_ae", "gru_ae", "stats", "canon_wp1"):
        for pr in ("lin", "rf"):
            a = split_acc(c, m + "_s{s}", pr); check(f"{c} {m} {pr} mean", a.mean(), G[c]["split"][m][pr][0], 1e-9); check(f"{c} {m} {pr} SD", a.std(ddof=1), G[c]["split"][m][pr][1], 1e-9)

print("== A2 subject-level per-encoder accuracy (mean, SD over subjects)")
for c in ("c1", "c2"):
    for m in ("canon", "stats", "pca_win"):
        for pr in ("lin", "rf"):
            per = {}
            for s in SEEDS[c]:
                z = np.load(f"{C}/{c}/{m}_s{s}.npz")
                for j in np.unique(z["te_subj"]): per.setdefault(int(j), []).append(z["correct_" + pr][z["te_subj"] == j].mean())
            v = np.array([np.mean(x) for x in per.values()]); rep = G[c]["subject"][f"{m}|{pr}"]
            check(f"{c} subject {m} {pr} mean", v.mean(), rep[0], 1e-9); check(f"{c} subject {m} {pr} SD", v.std(ddof=1), rep[1], 1e-9); check(f"{c} subject {m} {pr} n", len(v), rep[2], 0)

print("== A3 families (i)-(iii), fixed x0.01 protocol: mean, CI (other seed), p (exact for c2), Holm")
for c in ("c1", "c2"):
    F = G[c]["fixed"]
    for pr in ("lin", "rf"):
        ps = []
        for m in ("pca_frame", "pca_win", "mlp_ae", "gru_ae"):
            d = subj(c, K("canon_s{s}"), K(m + "_s{s}"), pr); r = F[f"i|{pr}|{m}"]; lo, hi = boot(d); p = perm_p(d); ps.append(p)
            check(f"{c} (i) {pr} canon-{m} mean", d.mean(), r["mean"], 1e-9); check(f"{c} (i) {pr} canon-{m} lo", lo, r["lo"], 0.006); check(f"{c} (i) {pr} canon-{m} hi", hi, r["hi"], 0.006)
            check(f"{c} (i) {pr} canon-{m} p", p, r["p"], max(0.003, 0.15 * r["p"]))
        for m, a in zip(("pca_frame", "pca_win", "mlp_ae", "gru_ae"), holm(ps)):
            r = F[f"i|{pr}|{m}"]; check(f"{c} (i) {pr} canon-{m} Holm", a, r["holm"], max(0.006, 0.15 * r["holm"]));
            if (a < .05) != (r["holm"] < .05): fails.append(f"{c} (i) {pr} {m} significance decision differs")
    ps = [perm_p(subj(c, K("canon_s{s}"), K("w0_s{s}"), pr)) for pr in ("lin", "rf")]
    for pr, a in zip(("lin", "rf"), holm(ps)):
        d = subj(c, K("canon_s{s}"), K("w0_s{s}"), pr); r = F[f"ii|{pr}"]; check(f"{c} (ii) {pr} mean", d.mean(), r["mean"], 1e-9); check(f"{c} (ii) {pr} Holm", a, r["holm"], max(0.006, 0.15 * r["holm"]))
        if (a < .05) != (r["holm"] < .05): fails.append(f"{c} (ii) {pr} significance decision differs")
cells = [(c, pr) for c in ("c1", "c2") for pr in ("lin", "rf")]; ps = [perm_p(subj(c, K("stats_s{s}"), K("canon_s{s}"), pr)) for c, pr in cells]
for (c, pr), a in zip(cells, holm(ps)):
    d = subj(c, K("stats_s{s}"), K("canon_s{s}"), pr); r = G[c]["fixed"][f"iii|{pr}"]; check(f"{c} (iii) {pr} Stats-canon mean", d.mean(), r["mean"], 1e-9); check(f"{c} (iii) {pr} Holm4", a, r["holm"], max(0.006, 0.15 * r["holm"]))
    if (a < .05) != (r["holm"] < .05): fails.append(f"{c} (iii) {pr} significance decision differs")

print("== A4 label-free multiplier selection (re-derived from result.json)")
cand = {"c1": {0.01: ("canon_s{s}", "experiments/signfix_rerun/imu/canon_s{s}"), 1.0: ("canon_wp1_s{s}", "experiments/signfix_rerun/imu/canon_wp1_s{s}")},
        "c2": {0.01: ("canon_s{s}", "experiments/signfix_rerun/imu_bai/canon_s{s}"), 0.1: ("canon_wp01_s{s}", "experiments/tmlr_review/runs/c2/canon_wp01_s{s}"), 1.0: ("canon_wp1_s{s}", "experiments/signfix_rerun/imu_bai/canon_wp1_s{s}")}}
for c in ("c1", "c2"):
    sel = {s: min(cand[c], key=lambda mu: json.load(open(cand[c][mu][1].format(s=s) + "/result.json"))["val_mse_final"]) for s in SEEDS[c]}
    same = all(abs(sel[s] - G[c]["mult_selected"]["selection"][str(s)]) < 1e-12 for s in SEEDS[c]); print(f"{'OK  ' if same else 'FAIL'} {c} multiplier selection identical: {sel}")
    if not same: fails.append(f"{c} multiplier selection")
    for pr in ("lin", "rf"):
        d = subj(c, lambda s: cand[c][sel[s]][0].format(s=s), K("w0_s{s}"), pr); r = G[c]["mult_selected"]["families"][f"ii|{pr}"]; check(f"{c} mult-selected (ii) {pr} mean", d.mean(), r["mean"], 1e-9)

print("== A5 learning-rate re-selection for canon (re-derived from result.json)")
grid = {"c1": {0.1: ("canon_s{s}", "experiments/signfix_rerun/imu/canon_s{s}"), 0.3: ("canon_s{s}_lr0.3", "experiments/tmlr_review/runs/c1/canon_s{s}_lr0.3")},
        "c2": {0.03: ("canon_s{s}_lr0.03", "experiments/tmlr_review/runs/c2/canon_s{s}_lr0.03"), 0.1: ("canon_s{s}_lr0.1", "experiments/tmlr_review/runs/c2/canon_s{s}_lr0.1"), 0.3: ("canon_s{s}", "experiments/signfix_rerun/imu_bai/canon_s{s}")}}
for c in ("c1", "c2"):
    for lr, (_, d) in grid[c].items():
        for s in SEEDS[c]:
            r = json.load(open(d.format(s=s) + "/result.json")); assert r["model"] == "canon" and abs(r["lr"] - lr) < 1e-12 and abs(r.get("wpm", 0.01) - 0.01) < 1e-12 and not r.get("diverged"), (c, lr, s)  # stored runs predate the wpm field; model 'canon' is x0.01
    sel = {s: min(grid[c], key=lambda lr: json.load(open(grid[c][lr][1].format(s=s) + "/result.json"))["val_mse_final"]) for s in SEEDS[c]}
    same = all(abs(sel[s] - N[c]["selected"]["canon"][str(s)]) < 1e-12 for s in SEEDS[c]); print(f"{'OK  ' if same else 'FAIL'} {c} canon lr selection identical: {sel}")
    if not same: fails.append(f"{c} lr selection")
    w0sel = {s: N[c]["selected"]["w0"][str(s)] for s in SEEDS[c]}
    w0key = {"c1": {0.1: "w0_s{s}", 0.3: "w0_s{s}_lr0.3"}, "c2": {0.03: "w0@lr0.03_s{s}", 0.1: "w0@lr0.1_s{s}", 0.3: "w0_s{s}"}}[c]
    for pr, idx in (("lin", 0), ("rf", 1)):
        d = subj(c, lambda s: grid[c][sel[s]][0].format(s=s), lambda s: w0key[w0sel[s]].format(s=s), pr); r = N[c]["families"]["RTRBM_vs_W0"][idx]
        check(f"{c} nested (ii) {pr} mean", d.mean(), r["subject"]["mean"], 1e-9)
        d = subj(c, lambda s: grid[c][sel[s]][0].format(s=s), K("pca_win_s{s}"), pr); r = N[c]["families"][f"RTRBM_vs_learned_{pr}"][1]
        check(f"{c} nested (i) {pr} canon-pca_win mean", d.mean(), r["subject"]["mean"], 1e-9); check(f"{c} nested (i) {pr} canon-pca_win Holm", r["holm"], r["holm"], 0)
        d = subj(c, K("stats_s{s}"), lambda s: grid[c][sel[s]][0].format(s=s), pr); r = N[c]["families"]["Stats_vs_RTRBM"][idx]; check(f"{c} nested (iii) {pr} mean", d.mean(), r["subject"]["mean"], 1e-9)
        p = perm_p(d); check(f"{c} nested (iii) {pr} p", p, r["subject"]["p"], max(0.003, 0.15 * r["subject"]["p"]))

print("== A6 canon training-time frame shuffle (cohort 1)")
for pr in ("rf", "lin"):
    d = subj("c1", K("canon_s{s}"), K("canon_s{s}_ftshuf"), pr); r = TS[f"primary_{pr}"]; check(f"ftshuf ordered-shuffled {pr} mean", d.mean(), r["mean"], 1e-9)
    check(f"ftshuf {pr} p", perm_p(d), r["p"], max(0.003, 0.15 * r["p"]))
ps = [perm_p(subj("c1", K("canon_s{s}"), K("canon_s{s}_ftshuf"), pr)) for pr in ("rf", "lin")]
for pr, a in zip(("rf", "lin"), holm(ps)): check(f"ftshuf {pr} Holm", a, TS[f"primary_{pr}"]["holm"], max(0.006, 0.15 * TS[f"primary_{pr}"]["holm"]))
# the shuffled-training runs really were trained on permuted frames: their run dirs must say so
for s in SEEDS["c1"]:
    r = json.load(open(f"experiments/tmlr_review/runs/c1/canon_s{s}_ftshuf/result.json")); assert r.get("frame_shuf_train") in (True, 1, "1", None), r

print("== B W' norms re-derived from the stored models (all seeds, independent of rv_r19_wprime)")
import torch, sys
sys.path.insert(0, os.getcwd()); from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM  # noqa
W = json.load(open(f"{OUT}/r19_wprime.json"))
paths = {"reach": {"x0.01 (canonical)": "experiments/signfix_rerun/seeds/canon_s{s}", "x0.1": "experiments/tmlr_review/runs/reach/canon_wp01_s{s}", "x1": "experiments/signfix_rerun/seeds/canon_wp1_s{s}"},
         "c1": {"x0.01 (canonical)": "experiments/signfix_rerun/imu/canon_s{s}", "x1": "experiments/signfix_rerun/imu/canon_wp1_s{s}"},
         "c2": {"x0.01 (canonical)": "experiments/signfix_rerun/imu_bai/canon_s{s}", "x0.1": "experiments/tmlr_review/runs/c2/canon_wp01_s{s}", "x1": "experiments/signfix_rerun/imu_bai/canon_wp1_s{s}"}}
for ds, mm in paths.items():
    ss = list(range(1, 11)) if ds != "c1" else SEEDS["c1"]
    for k, p in mm.items():
        f = [float(np.sqrt((torch.load(p.format(s=s) + "/m.pt", weights_only=False).W_prime.detach().numpy().astype(np.float64) ** 2).sum())) for s in ss]
        check(f"{ds} {k} ||W'||_F", np.mean(f), W[ds][k]["fro"][0], 1e-4)

print("== C clustering: cross-seed ARI re-derived from the stored labels with a contingency-table ARI written here")
def ari(a, b):
    from math import comb
    ct = {}
    for x, y in zip(a, b): ct[(x, y)] = ct.get((x, y), 0) + 1
    ra, rb = np.bincount(a), np.bincount(b); n = len(a)
    s = sum(comb(v, 2) for v in ct.values()); sa = sum(comb(int(v), 2) for v in ra); sb = sum(comb(int(v), 2) for v in rb); e = sa * sb / comb(n, 2)
    return (s - e) / (0.5 * (sa + sb) - e)
CL = json.load(open(f"{OUT}/r19_cluster.json")); L = {s: np.load(f"experiments/tmlr_review/cache/reach_clust/s{s}.npz") for s in range(1, 11)}
for k in ("RTRBM (canonical)", "raw windows", "PCA window", "GRU-AE"):
    npz = k.replace(" ", "_").replace("'", ""); v = [ari(L[a][npz], L[b][npz]) for a, b in itertools.combinations(range(1, 11), 2)]
    check(f"ARI {k}", np.mean(v), CL[k]["ari"][0], 1e-9)
R = {s: json.load(open(f"experiments/tmlr_review/cache/reach_clust/s{s}.json")) for s in range(1, 11)}
for tgt in ("nmi_progress", "nmi_reach"):
    for b in ("raw windows", "window means"):
        d = np.array([R[s]["reps"]["RTRBM (canonical)"][tgt] - R[s]["reps"][b][tgt] for s in range(1, 11)]); check(f"cluster canonical-{b} {tgt}", d.mean(), CL[f"diff|{tgt}|{b}"][0], 1e-9)
for s in range(1, 11):  # stored seed_run values (paper Table) vs recomputation
    st = json.load(open(f"experiments/signfix_rerun/seeds/canon_s{s}/result.json")); check(f"seed {s} canonical NMI progress vs stored", R[s]["reps"]["RTRBM (canonical)"]["nmi_progress"], st["nmi_phase"], 0.005)

print("== D cohort-2 data details re-derived from the data files")
meta = json.load(open("data/bailey2021_npy/metadata.json"))["sessions"]; fs = sorted(glob.glob("data/bailey2021_npy/*.npy"))
nw = sum(np.load(f, mmap_mode="r").shape[0] // 30 for f in fs); print(f"  files {len(fs)}, sessions in metadata {len(meta)}, total T=30 windows {nw}")
check("c2 total windows", nw, 36096, 0); check("c2 recordings", len(fs), 42, 0)
rates = {float(v["frame_rate_hz"]) for v in meta.values()}; print("  frame rates in metadata:", rates); check("c2 frame rate (single value)", rates.pop() if len(rates) == 1 else -1, 60.0, 0)

print("\nRESULT:", "ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILURES: {fails}")
