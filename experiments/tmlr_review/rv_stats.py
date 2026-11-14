"""Cluster (subject / episode) level inference helpers shared by the TMLR-review analyses (PREREGISTRATION_17, R3).
All functions are deterministic (fixed seeds)."""
import numpy as np
from scipy import stats


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.zeros(len(ps)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def paired_seed_contrast(a, b, B=4000, seed=0):
    """Mean difference over seeds, percentile bootstrap CI over seeds, paired t p (same as cm_analyze.contrast / the paper)."""
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    if n < 2 or d.std(ddof=1) == 0: return float(d.mean()), float("nan"), float("nan"), 1.0
    rng = np.random.default_rng(seed); bs = np.sort([rng.choice(d, n).mean() for _ in range(B)])
    return float(d.mean()), float(bs[int(0.025 * B)]), float(bs[int(0.975 * B) - 1]), float(stats.ttest_1samp(d, 0.0).pvalue)


class Appearances:
    """Per (split, cluster) sufficient statistics of a per-window binary outcome: correct[s][j], n[s][j] (cluster j in the test set of split s)."""
    def __init__(self, n, correct):
        self.n, self.correct = n, correct  # dicts: split -> {cluster: value}
        self.splits = sorted(n)
        self.clusters = sorted({j for s in n for j in n[s]})

    def acc(self, s, j): return self.correct[s][j] / self.n[s][j]


def subject_diffs(A, B):
    """Per-cluster contrast: mean over the cluster's test appearances of acc_A - acc_B. Returns (clusters, d)."""
    out = {}
    for s in A.splits:
        for j in A.n[s]:
            out.setdefault(j, []).append(A.acc(s, j) - B.acc(s, j))
    cl = sorted(out); return cl, np.array([np.mean(out[j]) for j in cl])


def subject_inference(d, B=10000, P=100000, seed=0):
    """d: per-cluster contrast. Mean, bootstrap-over-clusters 95% CI (percentile), sign-flip permutation p (two-sided), share positive."""
    d = np.asarray(d, float); n = len(d); rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n)); bs = np.sort(d[idx].mean(1))
    lo, hi = bs[int(0.025 * B)], bs[int(0.975 * B) - 1]
    flips = rng.choice([-1.0, 1.0], size=(P, n)); perm = np.abs((flips * d).mean(1)); obs = abs(d.mean())
    p = (1 + np.sum(perm >= obs - 1e-15)) / (P + 1)
    return dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), p=float(p), n=int(n), share_pos=float((d > 0).mean()), share_neg=float((d < 0).mean()))


def split_level_cluster_bootstrap(A, B, reps=4000, seed=0):
    """Paper-comparable estimand: mean over splits of split-level (acc_A - acc_B), CI by resampling clusters (with multiplicity) and recomputing every split."""
    cl = A.clusters; m = len(cl); pos = {j: i for i, j in enumerate(cl)}
    S = A.splits
    cA = np.zeros((len(S), m)); nA = np.zeros((len(S), m)); cB = np.zeros((len(S), m))
    for si, s in enumerate(S):
        for j in A.n[s]:
            cA[si, pos[j]] = A.correct[s][j]; nA[si, pos[j]] = A.n[s][j]; cB[si, pos[j]] = B.correct[s][j]
    def stat(w):
        den = nA @ w
        ok = den > 0
        return float(np.mean((cA @ w)[ok] / den[ok] - (cB @ w)[ok] / den[ok]))
    obs = stat(np.ones(m)); rng = np.random.default_rng(seed); bs = []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, m, m), minlength=m).astype(float); bs.append(stat(w))
    bs = np.sort(bs); return dict(mean=obs, lo=float(bs[int(0.025 * reps)]), hi=float(bs[int(0.975 * reps) - 1]))
