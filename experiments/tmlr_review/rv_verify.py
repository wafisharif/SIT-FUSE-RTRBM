"""Independent re-computation of headline numbers (does not import rv_stats or the analysis scripts) and comparison with the reported outputs in out/*.json.
Different RNG seeds / implementation choices are used on purpose (subject means via plain dictionaries, permutation p via exact enumeration for 11 subjects, bootstrap with another seed)."""
import os, json, itertools, glob
import numpy as np
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM")
C = "experiments/tmlr_review/cache"; OUT = "experiments/tmlr_review/out"
SEEDS = {"c1": range(11, 21), "c2": range(1, 11)}; fails = []
def check(name, mine, rep, tol):
    ok = abs(mine - rep) <= tol; print(f"{'OK  ' if ok else 'FAIL'} {name}: independent {mine:.5f} vs reported {rep:.5f} (tol {tol})");
    if not ok: fails.append(name)
def subj_contrast(c, ma, mb, pr, keyfmt=lambda m, s: f"{m}_s{s}"):
    acc = {}
    for s in SEEDS[c]:
        za, zb = np.load(f"{C}/{c}/{keyfmt(ma, s)}.npz"), np.load(f"{C}/{c}/{keyfmt(mb, s)}.npz"); sj = za["te_subj"]; assert (sj == zb["te_subj"]).all()
        for j in np.unique(sj):
            k = sj == j; acc.setdefault(int(j), []).append(za["correct_" + pr][k].mean() - zb["correct_" + pr][k].mean())
    return np.array([np.mean(v) for v in acc.values()])
def exact_sign_flip_p(d):
    n = len(d); obs = abs(d.mean()); cnt = 0
    for sg in itertools.product((-1, 1), repeat=n): cnt += abs((np.array(sg) * d).mean()) >= obs - 1e-12
    return cnt / 2 ** n
gm = json.load(open(f"{OUT}/gait_main.json")); gn = json.load(open(f"{OUT}/gait_nested.json"))
# 1. Table 4 means from raw per-window arrays
for c, pr, m, rep in (("c1", "rf", "canon_wp1", .577), ("c1", "rf", "stats", .649), ("c2", "rf", "canon_wp1", .610), ("c2", "lin", "stats", .567)):
    mine = np.mean([np.load(f"{C}/{c}/{m}_s{s}.npz")["correct_" + pr].mean() for s in SEEDS[c]]); check(f"Table4 {c} {pr} {m}", round(mine, 3), rep, 0.0011)
# 2. subject-level contrasts (mean + bootstrap CI with a different seed), compare with reported
for c, fam, idx, ma, mb, pr in (("c1", "RTRBM_vs_learned_baselines_rf", 1, "canon_wp1", "pca_win", "rf"), ("c1", "RTRBM_vs_W0", 1, "canon_wp1", "w0", "rf"), ("c2", "RTRBM_vs_learned_baselines_rf", 1, "canon_wp1", "pca_win", "rf"), ("c2", "RTRBM_vs_W0", 1, "canon_wp1", "w0", "rf")):
    d = subj_contrast(c, ma, mb, pr); rep = gm[c]["families"][fam][idx]["subject"]
    rng = np.random.default_rng(12345); bs = np.sort([rng.choice(d, len(d)).mean() for _ in range(20000)]); lo, hi = np.percentile(bs, [2.5, 97.5])
    check(f"{c} {ma}-{mb} {pr} mean", d.mean(), rep["mean"], 1e-9); check(f"{c} {ma}-{mb} {pr} CI lo", lo, rep["lo"], 0.006); check(f"{c} {ma}-{mb} {pr} CI hi", hi, rep["hi"], 0.006)
    if c == "c2":
        pe = exact_sign_flip_p(d); check(f"{c} {ma}-{mb} {pr} exact sign-flip p", pe, rep["p"], 0.004)  # reported p is a 100,000-flip Monte-Carlo estimate (s.e. ~0.0011)
# 3. nested selection: independent recomputation of the selected lr for two cells and the accuracy under selection
S2 = list(SEEDS["c2"]); sel_rep = gn["c2"]["selected"]["canon_wp1"]
for s in (3, 9):
    v = {lr: json.load(open(f"experiments/signfix_rerun/imu_bai/canon_wp1_s{s}" + ("" if lr == 0.3 else f"_lr{lr}") + "/result.json"))["val_mse_final"] for lr in (0.03, 0.1, 0.3)}
    mine = min(v, key=v.get); check(f"c2 canon_wp1 s{s} selected lr", mine, sel_rep[str(s)], 1e-12)
# 4. cohort-1 selected accuracy for W'=0 (rf) recomputed from the dirs
sel = gn["c1"]["selected"]["w0"]; acc = []
for s in SEEDS["c1"]:
    lr = sel[str(s)]; key = f"w0_s{s}" if lr == 0.1 else f"w0_s{s}_lr0.3"; acc.append(np.load(f"{C}/c1/{key}.npz")["correct_rf"].mean())
check("c1 W'=0 rf under selection", np.mean(acc), 0.531, 0.0006)
# 5. reach: R^2 of canon speed probe per split from raw predictions; W'=0; difference vs reported -0.034
rr = []
for nm in ("canon", "w0"):
    v = []
    for s in range(1, 11):
        z = np.load(f"{C}/reach/{nm}_s{s}.npz"); y, p = z["y_speed"], z["p0_speed"]; v.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    rr.append(np.mean(v))
check("reach speed canon - w0", rr[0] - rr[1], json.load(open(f"{OUT}/reach_main.json"))["canon_vs_w0"]["speed"]["mean"], 1e-6)  # float32 probe predictions
check("reach speed canon R2 vs paper 0.790", round(rr[0], 3), 0.790, 0.0011)
# 6. overlap numbers: independent permutation logic for cohort 2 seed 42
import sys; sys.path.insert(0, "experiments")
from imu_data_utils import split_imu_subjects
meta = json.load(open("data/bailey2021_npy/metadata.json"))["sessions"]; subs = sorted({m["subject"] for m in meta.values()}, key=lambda x: int(x[1:]))
idx = np.random.RandomState(42).permutation(len(subs)); n = len(subs); nt = int(n * .15); nv = int(n * .15); val42 = {subs[i] for i in idx[n - nt - nv:n - nt]}
tests = set()
for s in SEEDS["c2"]:
    ix = np.random.RandomState(s).permutation(n); tests |= {subs[i] for i in ix[n - nt:]}
check("c2 seed-42 validation subjects in some reported test set", len(val42 & tests), json.load(open(f"{OUT}/overlap.json"))["Cohort 2 (subjects), splits 1-10"]["val_in_some_test"], 0)
print("\nFAILED CHECKS:", fails if fails else "none")
