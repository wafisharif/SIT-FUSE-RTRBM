import json, numpy as np
from scipy import stats
rng = np.random.RandomState(0)
SEEDS = [str(s) for s in range(1, 11)]
TS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29]


def boot(fn, K, n=3000):
    v = [fn(rng.randint(0, K, K)) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


print("=== H2 (input S), subject-level ===")
R = json.load(open("rep_subj_h2.json"))
for tgt, (a, b) in {"speed": ("w0", "pca_win"), "incline": ("canon", "gru_ae"), "height": ("w0", "gru_ae")}.items():
    if tgt == "speed":
        def stat(m, idx):  # pooled R2 over resampled subjects, mean over splits
            out = []
            for s in SEEDS:
                x = np.array(R[s][f"speed|{m}"])[idx]
                n, sy, syy, sse = x.sum(0)
                out.append(1 - sse / (syy - sy ** 2 / n))
            return np.mean(out)
        K = len(R["1"]["ids"])
        full = stat(a, np.arange(K)) - stat(b, np.arange(K))
        ci = boot(lambda idx: stat(a, idx) - stat(b, idx), K)
        print(f"  speed pooled R2 {a} {stat(a, np.arange(K)):.3f} vs {b} {stat(b, np.arange(K)):.3f}: d={full:+.3f} subject-bootstrap CI [{ci[0]:+.3f},{ci[1]:+.3f}]")
    else:
        pa = np.nanmean([np.array(R[s][f"{tgt}|{a}"]) for s in SEEDS], 0)
        pb = np.nanmean([np.array(R[s][f"{tgt}|{b}"]) for s in SEEDS], 0)
        K = len(pa); d = pa - pb
        ci = boot(lambda idx: np.nanmean(d[idx]), K)
        print(f"  {tgt} per-subject within-direction rho {a} {np.nanmean(pa):.3f} vs {b} {np.nanmean(pb):.3f}: d={np.nanmean(d):+.3f} CI [{ci[0]:+.3f},{ci[1]:+.3f}]; {a} better in {(d > 0).sum()}/{K} subjects")

print("\n=== H9 (input P, 5% labels, RF), subject-level ===")
R = json.load(open("rep_subj_h9.json"))
ids = R["1"]["ids"]; K = len(ids)


def ba(C):
    d = np.diag(C); n = C.sum(1); ok = n > 0
    return np.mean(d[ok] / n[ok])


def stat9(m, cnt):
    return np.mean([ba((cnt[:, None, None] * np.array(R[s][m])).sum(0)) for s in SEEDS])


one = np.ones(K)
print("  pooled BA:", {m: round(float(stat9(m, one)), 3) for m in ["canon", "pca_frame", "pca_win", "mlp_ae", "gru_ae"]})
for b in ["pca_frame", "pca_win", "mlp_ae", "gru_ae"]:
    full = stat9("canon", one) - stat9(b, one)
    ci = boot(lambda idx: stat9("canon", np.bincount(idx, minlength=K).astype(float)) - stat9(b, np.bincount(idx, minlength=K).astype(float)), K, 1000)
    print(f"  canon vs {b:10s} d={full:+.3f} subject-bootstrap CI [{ci[0]:+.3f},{ci[1]:+.3f}]")

print("\n=== H24 (phase, canon_wp1 - w0), subject-level ===")
R = json.load(open("rep_subj_h24.json"))
K = len(R["1"]["ids"])


def r2(s, name, cnt):
    out = []
    for ti in range(10):
        sse = (cnt[:, None] * np.array(R[s]["sse"][name][ti])).sum(0)
        sy = (cnt[:, None] * np.array(R[s]["sy"][ti])).sum(0); syy = (cnt[:, None] * np.array(R[s]["syy"][ti])).sum(0)
        n = (cnt * np.array(R[s]["n"])).sum()
        out.append(np.mean(1 - sse / (syy - sy ** 2 / n)))
    return np.array(out)


def gain(cnt):
    return np.mean([r2(s, "canon_wp1", cnt) - r2(s, "w0", cnt) for s in SEEDS], 0)


g = gain(np.ones(K))
rho = stats.spearmanr(TS, g)[0]
print("  pooled R2 gain by t:", np.round(g, 3), " spearman rho(gain, t) =", round(float(rho), 3), " gain at t=29:", round(float(g[-1]), 3))
b = [gain(np.bincount(rng.randint(0, K, K), minlength=K).astype(float)) for _ in range(500)]
rhos = [stats.spearmanr(TS, x)[0] for x in b]
print(f"  subject-bootstrap CI: rho [{np.percentile(rhos, 2.5):+.3f},{np.percentile(rhos, 97.5):+.3f}]; gain(t=29) [{np.percentile([x[-1] for x in b], 2.5):+.3f},{np.percentile([x[-1] for x in b], 97.5):+.3f}]; gain(t=2) [{np.percentile([x[0] for x in b], 2.5):+.3f},{np.percentile([x[0] for x in b], 97.5):+.3f}]")
# per-subject direction
per = []
for i in range(K):
    c = np.zeros(K); c[i] = 1
    gi = gain(c); per.append((gi[-1] - gi[0]))
print("  subjects where the gain at t=29 exceeds the gain at t=2:", int((np.array(per) > 0).sum()), "of", K)
