"""Builds the LaTeX rows proposed for the paper from the stored results (no number is typed by hand). Writes out/latex_tables.tex."""
import os, json
import numpy as np
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM")
OUT = "experiments/tmlr_review/out"; C = "experiments/tmlr_review/cache"; L = []
def P(s=""): L.append(s)
ms = lambda v, d=3: f"${np.mean(v):.{d}f} \\pm {np.std(v, ddof=1):.{d}f}$"
# ---- Table A: reach, W' multiplier sweep (mean +- SD over 10 splits; same convention as the paper's Table 3: SD with ddof=1 -- verified below against the paper's W'=0 row)
rj = lambda p: json.load(open(p + "/result.json"))
SRC = [("$\\mathbf{W}'=0$", "experiments/signfix_rerun/seeds/w0_s{}"), ("$\\mathbf{W}'$ ($\\times0.01$, canonical)", "experiments/signfix_rerun/seeds/canon_s{}"), ("$\\mathbf{W}'$ ($\\times0.1$)", "experiments/tmlr_review/runs/reach/canon_wp01_s{}"), ("$\\mathbf{W}'$ ($\\times1$)", "experiments/signfix_rerun/seeds/canon_wp1_s{}")]
P("% ===== Table A (reach, W' learning-rate multiplier at base lr 1.0) =====")
rows = {}
for lab, pth in SRC:
    R = [rj(pth.format(s)) for s in range(1, 11)]; rows[lab] = R
    P(f"{lab} & {ms([r['test_mse'] for r in R], 0)} & {ms([r['r2_median'] for r in R])} & {ms([r['te_sil'] for r in R])} & {ms([r['probe_r2']['phase'] for r in R])} & {ms([r['probe_r2']['reach_trend'] for r in R])} & {ms([r['probe_r2']['speed'] for r in R])} \\\\")
# gate against the paper's published W'=0 / canonical rows (Table 3)
R0 = rows[SRC[0][0]]; Rc = rows[SRC[1][0]]
assert abs(np.mean([r['probe_r2']['speed'] for r in R0]) - .825) < .0006 and abs(np.std([r['probe_r2']['speed'] for r in R0], ddof=1) - .057) < .0006, "paper convention (ddof=1) check failed"
assert abs(np.mean([r['probe_r2']['phase'] for r in Rc]) - .786) < .0006 and abs(np.mean([r['test_mse'] for r in Rc]) - 539) < 1
# ---- Table B: gait multiplier (accuracy, split-level mean over 10 splits)
P("\n% ===== Table B (gait, W' multiplier; mean accuracy over ten splits) =====")
SEEDS = {"c1": range(11, 21), "c2": range(1, 11)}
for c, nm in (("c1", "Cohort 1"), ("c2", "Cohort 2")):
    for pr in ("lin", "rf"):
        cells = []
        for m in ("w0", "canon", "canon_wp01", "canon_wp1"):
            if c == "c1" and m == "canon_wp01": cells.append("--"); continue
            cells.append(f"{np.mean([np.load(f'{C}/{c}/{m}_s{s}.npz')['correct_' + pr].mean() for s in SEEDS[c]]):.3f}")
        P(f"{nm} & {'linear' if pr == 'lin' else 'random forest'} & " + " & ".join(cells) + " \\\\")
# ---- Table C: shuffle (gait, subject-level CIs from out/shuffle_gait.json; reach R2 from caches)
sg = json.load(open(f"{OUT}/shuffle_gait.json"))
P("\n% ===== Table C (frame-shuffle diagnostic, gait): original -> shuffled accuracy (probe fit on original training embeddings); subject-level change with 95% CI =====")
NM = {"canon_wp1": "RTRBM ($\\mathbf{W}'$ $\\times1$)", "canon": "RTRBM ($\\mathbf{W}'$ $\\times0.01$)", "w0": "RTRBM $\\mathbf{W}'=0$", "gru_ae": "GRU-AE", "pca_win": "PCA window", "mlp_ae": "MLP-AE", "pca_frame": "PCA frame", "stats": "Stats"}
for c, nm in (("c1", "Cohort 1"), ("c2", "Cohort 2")):
    for m in ("canon_wp1", "canon", "w0", "gru_ae", "pca_win"):
        a = sg[c]["models"][f"{m}_lin"]; b = sg[c]["models"][f"{m}_rf"]
        P(f"{nm} & {NM[m]} & {a['rel_change']:.3g} & {a['orig']:.3f}$\\to${a['shuf_a']:.3f} & {a['drop_subject']['mean']:+.3f} [{a['drop_subject']['lo']:+.3f}, {a['drop_subject']['hi']:+.3f}] & {b['orig']:.3f}$\\to${b['shuf_a']:.3f} & {b['drop_subject']['mean']:+.3f} [{b['drop_subject']['lo']:+.3f}, {b['drop_subject']['hi']:+.3f}] \\\\")
P("\n% ===== Table C2 (reach, T=20): probe R^2 original -> shuffled test windows =====")
def r2(nm, key, t):
    v = []
    for s in range(1, 11):
        z = np.load(f"{C}/reach/{nm}_s{s}.npz"); y, p = z["y_" + t], z[f"{key}_{t}"]; v.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return np.mean(v)
for nm, lab in (("canon_wp1", NM["canon_wp1"]), ("canon", NM["canon"]), ("w0", NM["w0"]), ("gru_ae", NM["gru_ae"]), ("pca_win", NM["pca_win"])):
    rel = np.mean([float(np.load(f"{C}/reach/{nm}_s{s}.npz")["rel_change"]) for s in range(1, 11)])
    P(f"{lab} & {rel:.3g} & " + " & ".join(f"{r2(nm, 'p0', t):.3f}$\\to${r2(nm, 'pa', t):.3f}" for t in ("phase", "reach_trend", "speed")) + " \\\\")
# ---- Table D: dimensions / compression
dm = json.load(open(f"{OUT}/dims.json"))
P("\n% ===== Table D (dimensions) =====")
for c, nm in (("c1", "Cohort 1"), ("c2", "Cohort 2")):
    d = dm[c]
    P(f"% {nm}: {d['channels']} channels x 30 frames = {d['values']} values; dims {d['dims']}")
    for D, v in d["pca_budget"].items(): P(f"% window PCA D={D}: lin {v['lin']:.3f} rf {v['rf']:.3f} var {v['var']}")
open(f"{OUT}/latex_tables.tex", "w").write("\n".join(L)); print("\n".join(L))
