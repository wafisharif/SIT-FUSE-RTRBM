"""R5 gait report: frame-shuffle diagnostic (PREREGISTRATION_17). Reads shuffle_w/{c1,c2}_s{seed}.json and _win.npz. Writes out/shuffle_gait.txt, out/shuffle_gait.json"""
import os, sys, json
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from rv_stats import Appearances, subject_diffs, subject_inference, paired_seed_contrast, holm
D = "experiments/tmlr_review/shuffle_w"; OUT = "experiments/tmlr_review/out"; os.makedirs(OUT, exist_ok=True)
SEEDS = {"c1": list(range(11, 21)), "c2": list(range(1, 11))}; MODELS = ["canon_wp1", "canon", "w0", "gru_ae", "pca_win", "mlp_ae", "pca_frame", "stats"]
NAME = {"canon_wp1": "RTRBM (W' x1)", "canon": "RTRBM (W' x0.01)", "w0": "RTRBM W'=0", "gru_ae": "GRU-AE", "pca_win": "PCA window", "mlp_ae": "MLP-AE", "pca_frame": "PCA frame", "stats": "Stats"}
ORDER_INVARIANT = ("w0", "mlp_ae", "pca_frame", "stats")
lines = []
def P(*a):
    lines.append(" ".join(str(x) for x in a)); print(lines[-1])
res = {}
for c in ("c1", "c2"):
    P("=" * 110); P({"c1": "Cohort 1 (splits 11-20)", "c2": "Cohort 2 (splits 1-10)"}[c])
    R = {s: json.load(open(f"{D}/{c}_s{s}.json")) for s in SEEDS[c]}; W = {s: np.load(f"{D}/{c}_s{s}_win.npz") for s in SEEDS[c]}
    # gates
    g_by = {m: max(R[s]["models"][m]["gate_max_abs_diff_vs_stored"] for s in R) for m in MODELS}
    g_store = max(g_by[m] for m in MODELS if m not in ("pca_win", "pca_frame"))
    g_rel_inv = max(R[s]["models"][m]["rel_embedding_change"] for s in R for m in ORDER_INVARIANT)
    P("[Gate] unshuffled embeddings recomputed vs stored, max abs diff per model: " + ", ".join(f"{NAME[m]} {g_by[m]:.1e}" for m in MODELS) + " (PCA models are refit from the training windows, so a different SVD build can change component signs / small directions; all trained models and Stats are exactly 0)")
    P(f"[Gate] order-invariant models (W'=0, MLP-AE, frame PCA, Stats): max relative change of the embedding under frame shuffling {g_rel_inv:.1e} (float32 round-off; must be < 1e-5)")
    assert g_store < 1e-5 and g_rel_inv < 1e-5
    g_inv = g_rel_inv
    res[c] = {"gate_store": g_store, "gate_invariant": g_inv, "models": {}}
    P(f"\n{'model':18s} {'rel.emb.change':>14s} | probe | {'original':>8s} {'shuf(a)':>8s} {'shuf(b)':>8s} | shuf(a)-orig split-level [CI]            | subject-level [CI] perm p")
    fam_p, fam_lab = [], []
    for m in MODELS:
        rel = np.mean([R[s]["models"][m]["rel_embedding_change"] for s in R])
        for pr in ("lin", "rf"):
            o = np.array([R[s]["models"][m]["orig"][pr] for s in R]); a = np.array([R[s]["models"][m]["shuf_a"][pr] for s in R]); b = np.array([R[s]["models"][m]["shuf_b"][pr] for s in R])
            sp = paired_seed_contrast(a, o)
            # subject level from per-window arrays
            n, cor_o, cor_a = {}, {}, {}
            for s in SEEDS[c]:
                subj = W[s]["te_subj"]; ok_o = W[s][f"{m}_A_0_{pr}"]; ok_a = W[s][f"{m}_A_1_{pr}"]; u = np.unique(subj)
                n[s] = {int(j): int((subj == j).sum()) for j in u}; cor_o[s] = {int(j): int(ok_o[subj == j].sum()) for j in u}; cor_a[s] = {int(j): int(ok_a[subj == j].sum()) for j in u}
                # consistency of the stored split accuracies with the per-window arrays
                assert abs(ok_o.mean() - R[s]["models"][m]["orig"][pr]) < 1e-12 and abs(ok_a.mean() - R[s]["models"][m]["shuf_a"][pr]) < 1e-12
            A_a, A_o = Appearances(n, cor_a), Appearances(n, cor_o); cl, d = subject_diffs(A_a, A_o); inf = subject_inference(d)
            P(f"{NAME[m]:18s} {rel:14.3g} | {pr:5s} | {o.mean():8.3f} {a.mean():8.3f} {b.mean():8.3f} | {sp[0]:+.3f} [{sp[1]:+.3f},{sp[2]:+.3f}] p={sp[3]:.3g} | {inf['mean']:+.3f} [{inf['lo']:+.3f},{inf['hi']:+.3f}] p={inf['p']:.3g}")
            res[c]["models"][f"{m}_{pr}"] = dict(rel_change=float(rel), orig=float(o.mean()), shuf_a=float(a.mean()), shuf_b=float(b.mean()), drop_split=sp, drop_subject=inf)
            if m in ("canon_wp1", "canon"): fam_p.append(inf["p"]); fam_lab.append(f"{NAME[m]} [{pr}]")
    adj = holm(fam_p); P("\nPre-registered D1/D2 (shuffled minus original < 0 for the two RTRBM variants x 2 probes; subject-level, one-sided reading of the two-sided CI; Holm over 4):")
    for lab, p_, a_ in zip(fam_lab, fam_p, adj):
        key = lab; P(f"   {lab:26s} perm p={p_:.4g} Holm={a_:.4g}")
    res[c]["D_holm"] = dict(zip(fam_lab, [float(x) for x in adj]))
json.dump(res, open(f"{OUT}/shuffle_gait.json", "w"), indent=1); open(f"{OUT}/shuffle_gait.txt", "w").write("\n".join(lines))
