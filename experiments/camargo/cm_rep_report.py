"""Replication report (PREREGISTRATION_7_phase.md, Addendum D). Prints everything; no tuning."""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_analyze as A

REP = "rep"
SEEDS = range(1, 11)
RB = ["canon", "canon_wp1", "w0"]
LB = ["pca_frame", "pca_win", "mlp_ae", "gru_ae"]
ALPHA = 0.05
rng = np.random.RandomState(0)
orig = {i: json.load(open(f"metrics_{i}.json")) for i in ("P", "S")}
J = lambda inp, s, st: json.load(open(f"{REP}/{inp}_s{s}_{st}.json"))
NP = lambda inp, s, st: np.load(f"{REP}/{inp}_s{s}_{st}.npz")


def om(inp, model, key):
    return np.array([orig[inp][f"{model}|{s}"][key] for s in SEEDS])


def rm(inp, model, group, key=None):
    out = []
    for s in SEEDS:
        v = J(inp, s, "core")[group][model]
        out.append(v[key] if key else v)
    return np.array(out)


def verdict(rows, adj, need_pos=True):
    return all(a < ALPHA and r[1] > 0 for r, a in zip(rows, adj))


def contrasts(pairs):
    rows = [A.contrast(a, b) for a, b in pairs]
    adj = A.holm([r[3] for r in rows])
    return rows, adj


def show(label, names, rows, adj, ref=None):
    for i, (n, r, a) in enumerate(zip(names, rows, adj)):
        extra = f"  orig d={ref[i]:+.3f}" if ref is not None else ""
        print(f"    {label}{n:<22s} d={r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}] p={r[3]:.4g} Holm={a:.4g}{'  pass' if (a < ALPHA and r[1] > 0) else '  ----'}{extra}")


def boot_counts(fn, k, n_boot=2000):
    out = []
    for _ in range(n_boot):
        out.append(fn(np.bincount(rng.randint(0, k, k), minlength=k).astype(float)))
    return np.percentile(out, [2.5, 97.5])


def conf_counts(y, p, subj, ids):
    C = np.zeros((len(ids), 4, 4))
    for i, sid in enumerate(ids):
        m = subj == sid
        np.add.at(C[i], (y[m].astype(int), p[m].astype(int)), 1)
    return C


def ba_from(C):
    d = np.diag(C); n = C.sum(1)
    ok = n > 0
    return float(np.mean(d[ok] / n[ok]))


def pair_auc(score, flag, subj, ids):
    """U[i,j] = #(pos in subject i, neg in subject j with score_pos > score_neg, ties 0.5); counts of pos/neg per subject."""
    K = len(ids)
    U = np.zeros((K, K)); Np = np.zeros(K); Nn = np.zeros(K)
    pos = [np.sort(score[(subj == s) & (flag == 1)]) for s in ids]
    neg = [np.sort(score[(subj == s) & (flag == 0)]) for s in ids]
    for i in range(K):
        Np[i], Nn[i] = len(pos[i]), len(neg[i])
        for j in range(K):
            lo = np.searchsorted(neg[j], pos[i], side="left"); hi = np.searchsorted(neg[j], pos[i], side="right")
            U[i, j] = (lo + 0.5 * (hi - lo)).sum()
    return U, Np, Nn


def auc_from(U, Np, Nn, c):
    return float(c @ U @ c / ((c @ Np) * (c @ Nn)))


print("=== replication on AB15-AB30 (13 subjects), frozen models, 10 splits ===")
# fixed encoders from ORIGINAL data
enc = {}
for inp in ("P", "S"):
    enc[inp] = max(RB, key=lambda m: om(inp, m, "rf").mean())
print("H1 fixed RBM encoder (best mean RF acc on original splits):", enc)
verdicts = {}

# ---------------- H1 ----------------
for inp in ("P", "S"):
    print(f"\nH1 mode accuracy, input {inp}  (mean over 10 splits; rep | orig)")
    for m in RB + ["statfeat"] + LB:
        print(f"  {m:10s} rf {rm(inp, m, 'h1', 'rf').mean():.3f} | {om(inp, m, 'rf').mean():.3f}    lin {rm(inp, m, 'h1', 'lin').mean():.3f} | {om(inp, m, 'lin').mean():.3f}")
    probes = ["rf"] if inp == "P" else ["rf", "lin"]
    ok_all = True
    for pr in probes:
        pairs = [(rm(inp, enc[inp], "h1", pr), rm(inp, b, "h1", pr)) for b in LB]
        rows, adj = contrasts(pairs)
        ref = [(om(inp, enc[inp], pr) - om(inp, b, pr)).mean() for b in LB]
        print(f"  {enc[inp]} vs learned baselines, {pr} probe (split-paired):")
        show("", LB, rows, adj, ref)
        ok_all &= verdict(rows, adj)
        cores = [NP(inp, s, "core") for s in SEEDS]
        ids = np.unique(cores[0]["subj"])
        CC = {m: [conf_counts(c["y"], c[f"{m}_{pr}"], c["subj"], ids) for c in cores] for m in [enc[inp]] + LB}
        lo_hi = []
        for b in LB:
            def fn(cnt, b=b):
                return np.mean([ba_from((cnt[:, None, None] * CC[enc[inp]][k]).sum(0)) - ba_from((cnt[:, None, None] * CC[b][k]).sum(0)) for k in range(10)])
            lo_hi.append(boot_counts(fn, len(ids)))
        print("   subject-level bootstrap 95% CI of the split-averaged difference:", [f"[{l:+.3f},{h:+.3f}]" for l, h in lo_hi])
        verdicts[f"H1_{inp}_{pr}_subjrobust"] = all(l > 0 for l, h in lo_hi)
    verdicts[f"H1_{inp}"] = ok_all

# ---------------- H2 (S) ----------------
print("\nH2 graded condition, input S (fixed best RBM / best learned baseline from original splits)")
pairs, names, refs = [], [], []
for t in ("speed_r2", "incline_rho_within", "height_rho_within"):
    be = max(RB, key=lambda m: om("S", m, t).mean())
    bb = max(LB, key=lambda m: om("S", m, t).mean())
    pairs.append((rm("S", be, "h2", t), rm("S", bb, "h2", t)))
    names.append(f"{t}: {be} vs {bb}")
    refs.append((om("S", be, t) - om("S", bb, t)).mean())
    print(f"   {t}: rep {be} {rm('S', be, 'h2', t).mean():.3f}, {bb} {rm('S', bb, 'h2', t).mean():.3f} | orig {om('S', be, t).mean():.3f}, {om('S', bb, t).mean():.3f}")
rows, adj = contrasts(pairs)
show("", names, rows, adj, refs)
verdicts["H2_S"] = verdict(rows, adj)
print("  (for reference) H2 on input P, same rule:")
pairsP, namesP = [], []
for t in ("speed_r2", "incline_rho_within", "height_rho_within"):
    be = max(RB, key=lambda m: om("P", m, t).mean()); bb = max(LB, key=lambda m: om("P", m, t).mean())
    pairsP.append((rm("P", be, "h2", t), rm("P", bb, "h2", t))); namesP.append(f"{t}: {be} vs {bb}")
rowsP, adjP = contrasts(pairsP)
show("", namesP, rowsP, adjP)

# ---------------- H3 ----------------
for inp in ("P", "S"):
    print(f"\nH3 free-energy novelty (AUROC level vs ramp+stair), input {inp}")
    R = [J(inp, s, "h3")["auroc"] for s in SEEDS]
    M = lambda k: np.array([r[k] for r in R])
    for k in ("fe", "pe", "re", "ar5", "mahal_frame", "mahal_diff", "pca_win", "mlp_ae", "gru_ae"):
        print(f"  {k:12s} {M(k).mean():.3f}")
    names = ["ar5", "mahal_diff", "pca_win"]
    rows, adj = contrasts([(M("fe"), M(b)) for b in names])
    show("fe vs ", names, rows, adj)
    verdicts[f"H3_{inp}"] = verdict(rows, adj)
    cores = [NP(inp, s, "h3") for s in SEEDS]
    mode = cores[0]["mode"]; sj = cores[0]["subj"]; ids = np.unique(sj)
    flag = (mode >= 2).astype(int)
    PU = {k: [pair_auc(c[k], flag, sj, ids) for c in cores] for k in ["fe"] + names}
    lo_hi = []
    for b in names:
        def fn(cnt, b=b):
            return np.mean([auc_from(*PU["fe"][k], cnt) - auc_from(*PU[b][k], cnt) for k in range(10)])
        lo_hi.append(boot_counts(fn, len(ids)))
    print("   subject-level bootstrap 95% CI:", [f"[{l:+.3f},{h:+.3f}]" for l, h in lo_hi])
    verdicts[f"H3_{inp}_subjrobust"] = all(l > 0 for l, h in lo_hi)
    for b in ("mlp_ae", "gru_ae"):
        c = A.contrast(M("fe"), M(b)); print(f"   (exploratory) fe vs {b}: d={c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}]")

# ---------------- H9 (P) ----------------
print("\nH9 label efficiency (5% labels, RF), input P")
for m in ["canon"] + LB:
    print(f"  {m:10s} {rm('P', m, 'h9').mean():.3f}")
e3 = json.load(open("e3.json"))
rows, adj = contrasts([(rm("P", "canon", "h9"), rm("P", b, "h9")) for b in LB])
show("canon vs ", LB, rows, adj, [(np.array(e3['canon']['0.05']['rf']) - np.array(e3[b]['0.05']['rf'])).mean() for b in LB])
verdicts["H9_P"] = verdict(rows, adj)

# ---------------- H21 / H24 ----------------
print("\nH21 / H24 gait phase (input P)")
PH = [J("P", s, "phase")["r2"] for s in SEEDS]
R = {m: np.array([p[m] for p in PH]) for m in ("canon_wp1", "w0", "canon")}
print("  t:        ", [2, 5, 8, 11, 14, 17, 20, 23, 26, 29])
for m in R:
    print(f"  {m:10s}", np.round(R[m].mean(0), 3))
c = A.contrast(R["canon_wp1"][:, -1], R["w0"][:, -1])
print(f"  H21 canon_wp1-w0 (t=29): d={c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}] p={c[3]:.4g}  (orig +0.020)")
verdicts["H21"] = bool(c[3] < ALPHA and c[1] > 0)
gain = R["canon_wp1"] - R["w0"]
rho = np.array([stats.spearmanr([2, 5, 8, 11, 14, 17, 20, 23, 26, 29], g)[0] for g in gain])
p = stats.ttest_1samp(rho, 0).pvalue
bs = np.percentile([rho[rng.randint(0, 10, 10)].mean() for _ in range(5000)], [2.5, 97.5])
print(f"  gain by t: {np.round(gain.mean(0), 3)}")
print(f"  H24 mean Spearman rho {rho.mean():+.3f} [{bs[0]:+.3f},{bs[1]:+.3f}] p={p:.4g} (orig +0.636)")
verdicts["H24"] = bool(rho.mean() > 0 and p < ALPHA and bs[0] > 0)

print("\n=== VERDICTS (original rule on the new subjects; *_subjrobust = subject-level bootstrap CI also excludes 0) ===")
for k, v in verdicts.items():
    print(f"  {k:22s} {'REPLICATED' if v else 'not replicated'}")
json.dump({k: bool(v) for k, v in verdicts.items()}, open("rep_verdicts.json", "w"), indent=1)
