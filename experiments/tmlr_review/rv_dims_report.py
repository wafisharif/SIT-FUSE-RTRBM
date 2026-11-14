"""R4: embedding dimensions, compression budgets (read from stored arrays / caches) and window-PCA at matched widths (descriptive; PREREGISTRATION_17 R4).
Writes out/dims.txt / dims.json."""
import os, sys, json
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from rv_stats import Appearances, subject_diffs, subject_inference
CACHE = "experiments/tmlr_review/cache"; OUT = "experiments/tmlr_review/out"
SEEDS_BY = {"c1": list(range(11, 21)), "c2": list(range(1, 11))}; PROBES = ("lin", "rf"); T = 30
CH = {"c1": 66, "c2": 18}; lines = []; res = {}
def P(*a):
    lines.append(" ".join(str(x) for x in a)); print(lines[-1])
P("Input size and embedding dimension per model (embedding dimensions read from the stored arrays; windows T=30)")
for c in ("c1", "c2"):
    S = SEEDS_BY[c]; nv = CH[c]; vals = T * nv
    dims = {m: int(np.load(f"{CACHE}/{c}/{m}_s{S[0]}.npz")["dim"]) for m in ("canon_wp1", "w0", "pca_frame", "pca_win", "mlp_ae", "gru_ae", "stats")}
    P(f"\n{ {'c1': 'Cohort 1', 'c2': 'Cohort 2'}[c]}: {nv} channels x {T} frames = {vals} input values per window")
    for m, d in dims.items(): P(f"   {m:10s} embedding dim {d:4d}  compression {vals / d:5.1f}x  per-frame width: " + {"canon_wp1": "64 hidden units/frame, time-mean", "w0": "64 hidden units/frame, time-mean", "pca_frame": f"{min(64, nv)} components/frame, time-mean", "pca_win": "none (flattened window, 64 components)", "mlp_ae": "64 tanh code/frame, time-mean", "gru_ae": "64 GRU state/frame, time-mean", "stats": "4 statistics per channel"}[m])
    res[c] = dict(channels=nv, values=vals, dims=dims)
    ref = {s: np.load(f"{CACHE}/{c}/w0_s{s}.npz")["te_subj"] for s in S}
    def app(m, pr):
        n, cor = {}, {}
        for s in S:
            z = np.load(f"{CACHE}/{c}/{m}_s{s}.npz"); assert np.array_equal(z["te_subj"], ref[s]); u = np.unique(z["te_subj"])
            n[s] = {int(j): int((z["te_subj"] == j).sum()) for j in u}; cor[s] = {int(j): int(z["correct_" + pr][z["te_subj"] == j].sum()) for j in u}
        return Appearances(n, cor)
    P(f"   window PCA at matched widths (descriptive; split-level mean accuracy, lin / rf; mean fraction of window variance retained) and RTRBM (paper model) minus window PCA, subject-level (no multiplicity correction)")
    rows = [("pca_win", dims["pca_win"])] + [(f"pcawin{D}", D) for D in {"c1": [66, 264], "c2": [18, 72]}[c]]
    res[c]["pca_budget"] = {}
    for m, D in rows:
        acc = [np.mean([np.load(f"{CACHE}/{c}/{m}_s{s}.npz")[f"correct_{pr}"].mean() for s in S]) for pr in PROBES]
        ve = np.mean([float(np.load(f"{CACHE}/{c}/{m}_s{s}.npz")["var_explained"]) for s in S]) if m.startswith("pcawin") else float("nan")
        out = []
        for pr in PROBES:
            cl, d = subject_diffs(app("canon_wp1", pr), app(m, pr)); inf = subject_inference(d); out.append(inf)
        P(f"   PCA window D={D:3d}: lin {acc[0]:.3f}  rf {acc[1]:.3f}  var {ve:.3f} | RTRBM - PCAwin lin {out[0]['mean']:+.3f} [{out[0]['lo']:+.3f},{out[0]['hi']:+.3f}] p={out[0]['p']:.3g}; rf {out[1]['mean']:+.3f} [{out[1]['lo']:+.3f},{out[1]['hi']:+.3f}] p={out[1]['p']:.3g}")
        res[c]["pca_budget"][str(D)] = dict(lin=float(acc[0]), rf=float(acc[1]), var=ve, vs_rtrbm_lin=out[0], vs_rtrbm_rf=out[1])
    st = [np.mean([np.load(f"{CACHE}/{c}/stats_s{s}.npz")[f"correct_{pr}"].mean() for s in S]) for pr in PROBES]
    P(f"   (Stats, {dims['stats']} dims: lin {st[0]:.3f} rf {st[1]:.3f}; RTRBM: lin {np.mean([np.load(f'{CACHE}/{c}/canon_wp1_s{s}.npz')['correct_lin'].mean() for s in S]):.3f} rf {np.mean([np.load(f'{CACHE}/{c}/canon_wp1_s{s}.npz')['correct_rf'].mean() for s in S]):.3f})")
json.dump(res, open(f"{OUT}/dims.json", "w"), indent=1, default=float); open(f"{OUT}/dims.txt", "w").write("\n".join(lines))
