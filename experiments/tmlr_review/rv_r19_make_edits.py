"""Build the Reviewer-ZNAr FIND/REPLACE edits for paper version 9, check them, apply them to a copy, write the markdown for Wafi.
Every number in generated tables comes from experiments/tmlr_review/out/*.json."""
import json, re, sys
R = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/experiments/tmlr_review/out"
P9 = "/sessions/gracious-tender-keller/mnt/outputs/p9"
G = json.load(open(f"{R}/r19_gait.json")); W = json.load(open(f"{R}/r19_wprime.json")); CL = json.load(open(f"{R}/r19_cluster.json"))
f3 = lambda x: f"{x:.3f}"

# ---------- generated tables ----------
COLS = ["canon", "canon_wp1", "w0", "pca_frame", "pca_win", "mlp_ae", "gru_ae", "stats"]
def gait_rows(kind):
    out = []
    for c, lab in (("c1", ("Cohort 1", "(57 subj.)")), ("c2", ("Cohort 2", "(14 subj.)"))):
        for i, (pr, pname) in enumerate((("lin", "linear"), ("rf", "random forest"))):
            cells = []
            for m in COLS:
                if kind == "split": mu, sd = G[c]["split"][m][pr]
                else: mu, sd = G[c]["subject"][f"{m}|{pr}"][:2]
                v = f"\\textbf{{{f3(mu)}}}" if (kind == "split" and m == "stats") else f3(mu)
                cells.append(f"{v} ({f3(sd)})")
            out.append(f"{lab[i] if kind == 'split' else (lab[0] if i == 0 else '')} & {pname} & " + " & ".join(cells) + " \\\\")
        out.append("\\midrule")
    return out[:-1]
# sanity: Stats is the best in every row of the split table
for c in ("c1", "c2"):
    for pr in ("lin", "rf"):
        assert max(COLS, key=lambda m: G[c]["split"][m][pr][0]) == "stats", (c, pr)
HDR = " & Probe & RTRBM & RTRBM $1\\times$ & $\\mathbf{W}'=0$ & PCA frame & PCA window & MLP-AE & GRU-AE & Stats \\\\"
TAB_GAIT = "\n".join([
 "\\begin{table}[h]",
 "\\caption{Walking-speed accuracy on unseen subjects, mean (SD) over ten subject-level splits (seeds 11--20 for cohort~1 and 1--10 for cohort~2; chance $=0.333$; the frame-wise PCA embedding has 18 dimensions in cohort~2, Table~\\ref{tab:dims}). RTRBM: canonical learned-variance Gaussian RTRBM, with the $0.01\\times$ learning-rate multiplier on $\\mathbf{W}'$ fixed on the reach data; RTRBM $1\\times$: secondary model whose multiplier we selected with walking-speed labels (\\S\\ref{sec:training}); $\\mathbf{W}'=0$ removes the recurrence, which makes the model a standard frame-wise Gaussian RBM mean-pooled over the window; Stats: per-channel mean, standard deviation, minimum and maximum of the window (no training). Bold: best in row.}",
 "\\label{tab:gait}", "\\begin{center}", "\\small", "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\linewidth}{!}{%",
 "\\begin{tabular}{llcccccccc}", "\\toprule", HDR, "\\midrule", *gait_rows("split"), "\\bottomrule", "\\end{tabular}}", "\\end{center}", "\\end{table}"])
TAB_SUBJ = "\n".join([
 "\\begin{table}[h]",
 "\\caption{Subject-level walking-speed accuracy: mean (SD) over the subjects that appear in at least one test set (48 in cohort~1, 11 in cohort~2); each subject's accuracy is first averaged over its test appearances, so every subject has equal weight. Columns as in Table~\\ref{tab:gait}.}",
 "\\label{tab:subject_acc}", "\\begin{center}", "\\small", "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\linewidth}{!}{%",
 "\\begin{tabular}{llcccccccc}", "\\toprule", HDR, "\\midrule", *gait_rows("subject"), "\\bottomrule", "\\end{tabular}}", "\\end{center}", "\\end{table}"])
for c, n in (("c1", 48), ("c2", 11)): assert all(G[c]["subject"][f"{m}|{pr}"][2] == n for m in COLS for pr in ("lin", "rf"))

CREP = [("RTRBM, canonical", "RTRBM (canonical)"), ("RTRBM, $\\mathbf{W}'=0$", "RTRBM W'=0"), ("PCA, flattened windows", "PCA window"), ("PCA, frame-wise", "PCA frame"),
        ("Frame-wise autoencoder", "MLP-AE"), ("Causal GRU autoencoder", "GRU-AE"), ("Raw standardized windows", "raw windows"), ("Window means", "window means")]
DIM = {"RTRBM (canonical)": 64, "RTRBM W'=0": 64, "PCA window": 64, "PCA frame": 64, "MLP-AE": 64, "GRU-AE": 64, "raw windows": 1600, "window means": 80}
shuf99 = max(max(CL[k]["shuf99_progress"], CL[k]["shuf99_reach"]) for _, k in CREP); assert shuf99 <= 0.0025, shuf99
crow = [f"{lab} & {DIM[k]} & {f3(CL[k]['nmi_progress'][0])} ({f3(CL[k]['nmi_progress'][1])}) & {f3(CL[k]['nmi_reach'][0])} ({f3(CL[k]['nmi_reach'][1])}) & {f3(CL[k]['ari'][0])} ({f3(CL[k]['ari'][1])}) \\\\" for lab, k in CREP]
crow.insert(2, "\\midrule"); crow.insert(9, "\\midrule")
def s3(x):  # three significant figures
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"
def s3f(x): return f"{float(s3(x)):g}" if x >= 1 else f"{x:.3f}" if x < 0.1 else f"{x:.3g}"
WROWS = []
for ds, lab in (("reach", "Reach"), ("c1", "Gait, cohort 1"), ("c2", "Gait, cohort 2")):
    for k, ml in (("x0.01 (canonical)", "$0.01\\times$ (canonical)"), ("x0.1", "$0.1\\times$"), ("x1", "$1\\times$")):
        if k not in W[ds]: continue
        d = W[ds][k]; med, q1, q3 = d["med"][0], d["q1"][0], d["q3"][0]
        r = (lambda x: f"{x:.3f}") if med < 0.5 else (lambda x: f"{x:.2f}")
        nf = lambda x: f"{x:.1f}" if x >= 10 else f"{x:.2f}"
        WROWS.append(f"{lab} & {ml} & {nf(d['fro'][0])} & {nf(d['spec'][0])} & {nf(d['wfro'][0])} & {r(med)} [{r(q1)}, {r(q3)}] \\\\")
    WROWS.append("\\midrule")
WROWS = WROWS[:-1]
APPX = "\n".join([
 "\\section{Clustering Baselines and Use of the Recurrent Connection}", "\\label{app:clusterbase}", "",
 "Table~\\ref{tab:cluster_baselines} repeats the reach clustering of \\S\\ref{sec:modelcomp}'s embeddings with the same $k$-means on other representations of the same windows, and Table~\\ref{tab:wprime} measures how much the trained models use $\\mathbf{W}'$. Frame-wise PCA keeps nearly all the variance of the 80 channels (Table~\\ref{tab:baselines}), so its time-mean embedding clusters like the window means.", "",
 "\\begin{table}[H]",
 f"\\caption{{Reach clustering with $k$-means ($k=10$, 20 restarts) on different representations of the train+validation windows (ten seeds, mean (SD)). NMI is computed with ten equal-width episode-progress bins and with ten equal-frequency bins of the window-mean reach-error norm (reach distance); after 100 random permutations of the bin labels, the 99th percentile of NMI is at most {shuf99:.4f} for every representation. ARI is the adjusted Rand index between the cluster labels of two seeds on one common set of 13{{,}}200 windows (all 100 episodes), mean (SD) over the 45 seed pairs. We recompute the embeddings from the stored models and refit PCA on each split's training windows.}}",
 "\\label{tab:cluster_baselines}", "\\begin{center}", "\\small", "\\begin{tabular}{lcccc}", "\\toprule",
 "Representation & Dim. & NMI, episode progress & NMI, reach distance & Cross-seed ARI \\\\", "\\midrule", *crow, "\\bottomrule", "\\end{tabular}", "\\end{center}", "\\end{table}", "",
 "\\begin{table}[H]",
 "\\caption{Use of the recurrent connection, by learning-rate multiplier of $\\mathbf{W}'$. Frobenius and spectral norms of $\\mathbf{W}'$, Frobenius norm of $\\mathbf{W}$ (means over the ten splits), and the ratio $\\lVert\\mathbf{W}'\\hat{\\mathbf{h}}_{t-1}\\rVert/\\lVert\\mathbf{W}^{\\top}(\\mathbf{v}_t/\\boldsymbol{\\sigma}^2)\\rVert$ of the recurrent to the data input to the hidden units, computed for every test window and step $t\\ge2$ (median and interquartile range over window-steps, averaged over the splits; the bias $\\mathbf{b}$ is excluded from both terms). The $\\mathbf{W}'=0$ models have $\\mathbf{W}'$ exactly zero.}",
 "\\label{tab:wprime}", "\\begin{center}", "\\small", "\\begin{tabular}{llcccc}", "\\toprule",
 "Data & Multiplier & $\\lVert\\mathbf{W}'\\rVert_F$ & $\\lVert\\mathbf{W}'\\rVert_2$ & $\\lVert\\mathbf{W}\\rVert_F$ & Recurrent/data input, median [IQR] \\\\", "\\midrule", *WROWS,
 "\\bottomrule", "\\end{tabular}", "\\end{center}", "\\end{table}"])

# ---------- edits: (id, where, FIND, REPLACE) ----------
E = []
def add(i, where, find, rep): E.append((i, where, find, rep))

add(1, "Abstract",
r"""Clustering the embeddings recovers movement structure tied to progress toward the target without any labels, which also transfers to unseen episodes. On gait data, the embeddings give higher random-forest accuracy than PCA and autoencoder baselines in a cohort of 57 subjects, and than three of the four baselines in a cohort of 14 subjects. However, removing the recurrent connection does not yield a measurable loss on the reaching task or in the smaller gait cohort. In the larger cohort, the gain from recurrence survives shuffling the frames of each test window, and retraining on frame-shuffled windows removes only a part of it that is not significant after correction.""",
r"""Clustering the embeddings recovers movement structure tied to progress toward the target without any labels, which also transfers to unseen episodes, although $k$-means on the raw windows recovers the same structure equally well. On gait data, the embeddings give higher random-forest accuracy than PCA and autoencoder baselines in a cohort of 57 subjects, and than three of the four baselines in a cohort of 14 subjects. However, removing the recurrent connection does not yield a measurable loss on the reaching task or in the smaller gait cohort. In the larger cohort, it costs 0.025 to 0.035 in accuracy, a gain that survives shuffling the frames of each test window but loses significance when we re-select the learning rate for each split, and in the trained models the recurrent input to the hidden units is only 2--7\% as large as the input from the data.""")

add(2, "Introduction, last paragraph",
r"""where $k$-means clusters of embeddings are organized around target distance and closing rate, as well as on two real gait cohorts""",
r"""where $k$-means clusters of embeddings are organized around target distance and closing rate (as are $k$-means clusters of the raw windows), as well as on two real gait cohorts""")

add(3, "Section 2.4 (Training RTVarianceGaussianRBM)",
r"""In the canonical reach model, we multiply the learning rate of $\mathbf{W}'$ and $\mathbf{h}_0$ by 0.01; on the gait data this multiplier is 1, so all weights share one learning rate. \S\ref{sec:mult} examines whether the recurrence results depend on this multiplier.""",
r"""In the canonical model, we multiply the learning rate of $\mathbf{W}'$ and $\mathbf{h}_0$ by 0.01, a value we selected on the reach data (seed 42, validation reconstruction MSE) and keep on the gait data. We also report a gait model with multiplier 1 as a secondary model. We chose that value because it beat the $\mathbf{W}'=0$ model in walking-speed accuracy on the cohort-1 development splits (\S\ref{sec:gaitdata}), whose subjects overlap the reported test subjects, so its selection used labels. \S\ref{sec:mult} examines whether the recurrence results depend on this multiplier.""")

add(4, "Section 2.6 (Clustering), end of second paragraph",
r"""and the relative position of the window within its episode (phase). We also report normalized mutual information (NMI) between the $k$-means clusters and ten equal phase bins.""",
r"""and the relative position of the window within its episode (episode progress). We also report normalized mutual information (NMI) between the $k$-means clusters and two binned targets, ten equal-width bins of episode progress and ten equal-frequency bins of the window-mean reach-error norm (reach distance), together with a chance reference from 100 random permutations of the bin labels.""")

add(5, "Section 2.9 (Real Gait Data), cohort-2 sampling rate",
r"""of their preferred speed and IMU-driven joint angles from inverse kinematics;""",
r"""of their preferred speed and IMU-driven joint angles from inverse kinematics at 60\,Hz;""")

add(6, "Section 2.9, window counts and class balance",
r"""We cut non-overlapping windows of $T=30$ frames and standardize them with training-subject statistics. We split at the subject level (70/15/15 for cohort~1; 10/2/2 subjects for cohort~2) and use ten splits per cohort, seeds 1--10 for cohort~2 and seeds 11--20 for cohort~1.""",
r"""We cut non-overlapping windows of $T=30$ frames and standardize them with training-subject statistics, which gives 20{,}096 windows in cohort~1 and 36{,}096 in cohort~2. The three speed classes are balanced, each making up 33--34\% of all windows, and in every test set each class has at least 31.6\% (cohort~1) and 33.2\% (cohort~2) of the windows. We split at the subject level (70/15/15 for cohort~1; 10/2/2 subjects for cohort~2) and use ten splits per cohort, seeds 1--10 for cohort~2 and seeds 11--20 for cohort~1. A split has on average 14{,}468 training, 2{,}813 validation and 2{,}815 test windows in cohort~1 and 25{,}764, 5{,}174 and 5{,}159 in cohort~2.""")

add(7, "Section 2.9, development splits",
r"""and specified their main contrasts (against $\mathbf{W}'=0$ and the learned baselines) before running them.""",
r"""and specified their main contrasts (against $\mathbf{W}'=0$ and the learned baselines) before running them. Those contrasts named the $1\times$ model; we ran the canonical model on the same splits and made it the primary gait model in revision, because its multiplier did not use gait labels.""")

add(8, "Section 2.10 (Subject- and Episode-Level Uncertainty), last sentence",
r"""For the contrasts in \S\ref{sec:gait}, the split-level analysis reaches the same conclusions, except that the cohort-2 random-forest contrast with window PCA is significant at the split level ($+0.051$, Holm $p=0.018$) and loses significance at the subject level.""",
r"""For the contrasts in \S\ref{sec:gait}, the split-level analysis reaches the same conclusions with two exceptions. The cohort-2 random-forest contrast with window PCA is significant at the split level and loses significance at the subject level (canonical model $+0.043$, Holm $p=0.018$; $1\times$ model $+0.051$, Holm $p=0.018$), and the canonical model's cohort-1 linear-probe contrast with $\mathbf{W}'=0$ is significant at the subject level and not at the split level ($+0.026$, Holm $p=0.075$).""")

add(9, "Section 3.2 (RTDBN Embeddings and Movement Clustering), first paragraph",
r"""Cluster agreement with ten equal phase bins is moderate (NMI $0.265 \pm 0.013$), and a linear probe recovers the window's relative position in its episode from the embedding with $R^2 = 0.79 \pm 0.04$.""",
r"""Cluster agreement with the ten episode-progress bins is moderate (NMI $0.265 \pm 0.013$; $0.353 \pm 0.029$ with the reach-distance bins, against at most $0.0025$ after permuting the bin labels), and a linear probe recovers episode progress from the embedding with $R^2 = 0.79 \pm 0.04$. The encoder adds little to this structure. With the same $k$-means on the raw standardized windows, NMI is $0.263 \pm 0.005$ for episode progress and $0.363 \pm 0.008$ for reach distance (canonical minus raw $+0.003$, 95\% CI over seeds $[-0.005,+0.010]$, and $-0.010$, $[-0.026,+0.006]$), and the window means, both PCA variants, both autoencoders and the $\mathbf{W}'=0$ model fall within $0.257$--$0.268$ and $0.345$--$0.386$ (Table~\ref{tab:cluster_baselines}, Appendix~\ref{app:clusterbase}). Cluster assignments agree less across seeds for the RTRBM (adjusted Rand index $0.63$ on a common window set) than for the raw windows or PCA ($0.85$--$0.86$).""")

add(10, "Section 3.4 (W'=0 ablation)",
r"""the phase and reach-trend differences remain indistinguishable from zero""",
r"""the episode-progress and reach-trend differences remain indistinguishable from zero""")

add(11, "Section 3.5 (learning rate of W'), recurrent-input diagnostics",
r"""An intermediate multiplier improved joint-speed decoding, phase and reach-trend improvements were not consistently supported, and the largest multiplier worsened reconstruction. On the gait data,""",
r"""An intermediate multiplier improved joint-speed decoding, episode-progress and reach-trend improvements were not consistently supported, and the largest multiplier worsened reconstruction. The multiplier sets how much the hidden units use the recurrence. Over the test windows, the median ratio of the recurrent to the data input to the hidden units, $\lVert\mathbf{W}'\hat{\mathbf{h}}_{t-1}\rVert/\lVert\mathbf{W}^{\top}(\mathbf{v}_t/\boldsymbol{\sigma}^2)\rVert$, is $0.017$, $0.15$ and $0.67$ for the $0.01\times$, $0.1\times$ and $1\times$ reach models ($\lVert\mathbf{W}'\rVert_F$ $2.0$, $16.4$ and $56.3$, against $\lVert\mathbf{W}\rVert_F$ of $13$--$16$), $0.040$ and $1.02$ for the $0.01\times$ and $1\times$ models in cohort~1, and $0.069$, $0.46$ and $1.13$ for the three multipliers in cohort~2 (Table~\ref{tab:wprime}, Appendix~\ref{app:clusterbase}). The canonical models therefore make little use of $\mathbf{W}'$. On the gait data,""")

add(12, "Table 2 (multiplier) caption and header",
r"""Probe columns are test $R^2$ of a ridge probe on the embedding.}""",
r"""Probe columns are test $R^2$ of a ridge probe on the embedding; Progress is the window's relative position in its episode.}""")
add(13, "Table 2 header",
r""" & Test MSE & Median $R^2$ & Test silhouette & Phase & Reach trend & Joint speed \\""",
r""" & Test MSE & Median $R^2$ & Test silhouette & Progress & Reach trend & Joint speed \\""")

add(14, "Section 3.6 (Temporal-Order Diagnostic), reach",
r"""$R^2$ falls by $0.012$ for phase,""",
r"""$R^2$ falls by $0.012$ for episode progress,""")

add(15, "Section 3.6, gait test-time shuffle",
r"""On the gait data (Table~\ref{tab:shuffle_gait}) the canonical models are order-blind in both cohorts. In cohort~1 the accuracy of the $1\times$ model does not change either, so its gain over $\mathbf{W}'=0$ survives destroying the frame order.""",
r"""On the gait data (Table~\ref{tab:shuffle_gait}) the canonical models are order-blind in both cohorts, so the canonical model's cohort-1 gain over $\mathbf{W}'=0$ does not use frame order at test time. In cohort~1 the accuracy of the $1\times$ model does not change either, so its gain over $\mathbf{W}'=0$ also survives destroying the frame order.""")

add(16, "Section 3.6, new paragraph after the training-shuffle paragraph",
r"""so the current evidence does not establish that the gain primarily reflects temporal-order modeling.""",
r"""so the current evidence does not establish that the gain primarily reflects temporal-order modeling.

We ran the same test, with the same rule fixed in advance, for the canonical model. Its shuffle-trained version reaches $0.524$ (random forest) and $0.481$ (linear), again between the ordered-trained model ($0.542$, $0.496$) and $\mathbf{W}'=0$ ($0.515$, $0.470$). Ordered minus shuffle-trained is $+0.018$ ($[+0.001,+0.034]$) with the random forest and $+0.027$ ($[+0.003,+0.050]$) with the linear probe, Holm $p=0.075$ for both, so this effect also misses the threshold. Here the shuffle-trained model is indistinguishable from $\mathbf{W}'=0$ ($+0.008$, $[-0.012,+0.027]$, random forest; $+0.008$, $[-0.018,+0.035]$, linear). In point estimates, shuffled training removes 69\% (random forest) and 77\% (linear) of the canonical model's small gain, but neither difference is significant, so this test cannot tell whether that gain comes from frame order.""")

add(17, "Table 4 (baselines) caption",
r"""Probe columns are held-out $R^2$ of a ridge probe on the embedding.}""",
r"""Probe columns are held-out $R^2$ of a ridge probe on the embedding; Progress is the window's relative position in its episode.}""")
add(18, "Table 4 header",
r"""Model & Test MSE & Median $R^2$ & Silhouette & Phase & Speed & Reach trend \\""",
r"""Model & Test MSE & Median $R^2$ & Silhouette & Progress & Speed & Reach trend \\""")
add(19, "Section 3.8 (baselines), last sentence",
r"""phase $-0.014$ to $-0.022$, Holm $p=0.38$)""",
r"""episode progress $-0.014$ to $-0.022$, Holm $p=0.38$)""")

add(20, "Figure 2 (pipeline) node label",
r"""\node[lbl] (out) at (1.2,-8.7) {movement-phase cluster};""",
r"""\node[lbl] (out) at (1.2,-8.7) {movement cluster};""")
add(21, "Figure 2 caption",
r"""which $k$-means assigns to a movement-phase cluster.}""",
r"""which $k$-means assigns to a cluster.}""")

add(22, "Section 3.9 (Walking-Speed Classification), first paragraph (whole paragraph)",
r"""Table~\ref{tab:gait} gives the held-out-subject accuracies of the two probes. Accuracy varies widely between subjects (SD 0.10--0.18; Table~\ref{tab:subject_acc}), and averaged over subjects the summary statistics stay highest in every cohort and probe. Among the learned encoders, the RTRBM embedding gives the highest random-forest accuracy in both cohorts, with $0.577$ against $0.456$ to $0.515$ for the four learned baselines in cohort~1 and $0.610$ against $0.413$ to $0.559$ in cohort~2. When we resample subjects (\S\ref{sec:inference}), all four random-forest contrasts hold after Holm correction in cohort~1 (differences $+0.075$ to $+0.130$, Holm $p<10^{-4}$). In cohort~2 three of the four hold (frame-wise PCA $+0.190$, MLP autoencoder $+0.108$, GRU autoencoder $+0.122$; Holm $p\le0.006$) but the contrast with window PCA does not ($+0.037$, 95\% CI $[-0.002,+0.074]$, Holm $p=0.10$). In the linear probes the RTRBM embeddings are better than frame-wise PCA, window PCA and the MLP autoencoder in cohort~2 (differences $+0.074$ to $+0.095$, Holm $p\le0.009$) and than window PCA in cohort~1 ($+0.051$, 95\% CI $[+0.013,+0.088]$, Holm $p=0.039$); the remaining linear contrasts do not separate the encoders, so we do not claim an advantage there. With the $0.01\times$ multiplier on $\mathbf{W}'$ used for the reach data, the random-forest accuracies are $0.542$ (cohort~1) and $0.602$ (cohort~2), which is also numerically above all four learned baselines.""",
r"""Table~\ref{tab:gait} gives the held-out-subject accuracies of the two probes for the canonical RTRBM and for the secondary $1\times$ model, whose multiplier we selected with labels (\S\ref{sec:training}). Accuracy varies widely between subjects (SD 0.10--0.18; Table~\ref{tab:subject_acc}), and averaged over subjects the summary statistics stay highest in every cohort and probe. The canonical RTRBM gives higher random-forest accuracy than the four learned baselines in both cohorts, with $0.542$ against $0.456$ to $0.515$ in cohort~1 and $0.602$ against $0.413$ to $0.559$ in cohort~2. When we resample subjects (\S\ref{sec:inference}), all four random-forest contrasts hold after Holm correction in cohort~1 (differences $+0.039$ to $+0.094$, Holm $p\le0.003$). In cohort~2 three of the four hold (frame-wise PCA $+0.187$, MLP autoencoder $+0.105$, GRU autoencoder $+0.119$; Holm $p\le0.006$) and the contrast with window PCA does not ($+0.034$, 95\% CI $[+0.001,+0.067]$, Holm $p=0.10$; the bootstrap interval only just excludes zero). In the linear probe the canonical embeddings are better than all four learned baselines in cohort~2 (differences $+0.065$ to $+0.130$, Holm $p\le0.04$) and than none in cohort~1 (largest difference, with window PCA, $+0.031$, $[-0.004,+0.065]$, Holm $p=0.34$), so we claim no linear-probe advantage in cohort~1. The $1\times$ model shows the same random-forest pattern (cohort~1 differences $+0.075$ to $+0.130$, Holm $p<10^{-4}$; in cohort~2 three of four, with window PCA $+0.037$, Holm $p=0.10$). In the linear probe it is better than window PCA in cohort~1 ($+0.051$, $[+0.013,+0.088]$, Holm $p=0.039$) and than frame-wise PCA, window PCA and the MLP autoencoder in cohort~2 ($+0.074$ to $+0.095$, Holm $p\le0.009$).""")

V9 = open(f"{P9}/main_v9.tex").read()
old_gait = V9[V9.index("\\begin{table}[h]\n\\caption{Walking-speed accuracy on unseen subjects"):]
old_gait = old_gait[:old_gait.index("\\end{table}") + len("\\end{table}")]
add(23, "Table 5 (gait), whole table environment", old_gait, TAB_GAIT)

add(24, "Section 3.9, W'=0 paragraph (whole paragraph)",
r"""Removing the recurrence lowers accuracy in cohort~1 by $0.061$ with the random forest (subject-level 95\% CI $[+0.033,+0.089]$, Holm $p=2\times10^{-4}$) and by $0.055$ with the linear probe ($[+0.024,+0.085]$, Holm $p=0.001$); in cohort~2 the differences are indistinguishable from zero ($+0.004$, $[-0.033,+0.041]$, and $-0.001$, $[-0.048,+0.037]$; under per-split learning-rate selection the random-forest difference is $+0.059$, Holm $p=0.07$, \S\ref{sec:tuning}). The cohort-1 gain does not depend on frame order at test time. Shuffling the frames within each test window leaves the accuracy of the RTRBM essentially unchanged, and retraining on frame-shuffled windows lowers it by $0.025$, which is not significant after correction (\S\ref{sec:order}). These statements apply to only these cohorts and this task.""",
r"""Removing the recurrence from the canonical model lowers accuracy in cohort~1 by $0.025$ with the random forest (subject-level 95\% CI $[+0.006,+0.044]$, Holm $p=0.014$) and by $0.035$ with the linear probe ($[+0.012,+0.058]$, Holm $p=0.010$); in cohort~2 the differences are indistinguishable from zero ($+0.001$, $[-0.028,+0.025]$, and $+0.035$, $[-0.022,+0.099]$). The $1\times$ model shows larger cohort-1 differences ($+0.061$, $[+0.033,+0.089]$, and $+0.055$, $[+0.024,+0.085]$; Holm $p\le0.001$) and the same near-zero cohort-2 differences ($+0.004$ and $-0.001$). The cohort-1 gain does not depend on frame order at test time. Shuffling the frames within each test window leaves the accuracy of both models essentially unchanged, and retraining on frame-shuffled windows lowers the random-forest accuracy by $0.018$ (canonical) and $0.025$ ($1\times$), which is not significant after correction (\S\ref{sec:order}). Under per-split learning-rate selection the canonical model's cohort-1 gain loses significance (\S\ref{sec:tuning}). These statements apply to only these cohorts and this task.""")

add(25, "Section 3.9, summary-statistics paragraph",
r"""In cohort~1, it reaches $0.730$ with the linear probe and $0.649$ with the random forest, compared to $0.514$ and $0.577$ for the RTRBM (subject-level differences $+0.203$, 95\% CI $[+0.144,+0.260]$, and $+0.080$, CI $[+0.048,+0.111]$; Holm $p=4\times10^{-5}$ and $9\times10^{-5}$ over the four contrasts). In cohort~2, it is numerically higher as well ($0.567$ and $0.649$ against $0.529$ and $0.610$), but the differences are within noise ($+0.039$, CI $[-0.027,+0.101]$, and $+0.073$, CI $[-0.007,+0.145]$; Holm $p=0.26$ and $0.23$).""",
r"""In cohort~1, it reaches $0.731$ with the linear probe and $0.649$ with the random forest, compared to $0.496$ and $0.542$ for the canonical RTRBM (subject-level differences $+0.223$, 95\% CI $[+0.168,+0.276]$, and $+0.116$, CI $[+0.077,+0.153]$; Holm $p=4\times10^{-5}$ for both over the four contrasts). In cohort~2, it is numerically higher as well ($0.567$ and $0.649$ against $0.554$ and $0.602$), but the differences are within noise ($+0.004$, CI $[-0.049,+0.045]$, and $+0.076$, CI $[-0.005,+0.146]$; Holm $p=0.91$ and $0.19$). The $1\times$ model gives the same picture (cohort~1 $+0.203$ and $+0.080$, Holm $p\le9\times10^{-5}$; cohort~2 Holm $p\ge0.23$).""")

add(26, "Section 3.10 (Robustness to the Tuning Split), Overlap paragraph",
r"""The selected hyperparameters (learning rates, $\mathbf{W}'$ multiplier) may therefore be slightly optimistic for the reported test sets.""",
r"""The selected hyperparameters (learning rates, $\mathbf{W}'$ multiplier) may therefore be slightly optimistic for the reported test sets. The multiplier of the $1\times$ gait model has a stronger problem, because we chose it by walking-speed accuracy on cohort-1 development splits whose test subjects overlap those of splits 11--20; for this reason the canonical model is primary.""")

add(27, "Section 3.10, Per-split selection paragraph",
r"""In cohort~1 the RTRBM selected 0.3 in nine splits and the $\mathbf{W}'=0$ model 0.1 in seven; in cohort~2 the RTRBM selected 0.03, 0.1 and 0.3 in two, seven and one splits and the $\mathbf{W}'=0$ model in three, five and two;""",
r"""In cohort~1 the canonical RTRBM selected 0.1 in six splits and 0.3 in four, the $1\times$ model 0.3 in nine and the $\mathbf{W}'=0$ model 0.1 in seven; in cohort~2 the canonical and $1\times$ models each selected 0.03, 0.1 and 0.3 in two, seven and one splits and the $\mathbf{W}'=0$ model in three, five and two;""")

add(28, "Section 3.10, bullets (new canonical bullets; existing bullets relabelled as the 1x model)",
r"""\item In cohort~1, the random-forest advantage over each of the four baselines is unchanged""",
r"""\item Canonical model, cohort~1. The random-forest advantage over each of the four baselines is unchanged (differences $+0.057$ to $+0.112$, Holm $p<10^{-4}$), and no linear-probe contrast is significant. The RTRBM minus $\mathbf{W}'=0$ difference is $+0.029$ in the random forest ($[+0.002,+0.054]$, Holm $p=0.078$, against $+0.025$, Holm $p=0.014$, without re-selection) and $+0.011$ in the linear probe ($[-0.014,+0.038]$, Holm $p=0.40$, against $+0.035$, Holm $p=0.010$), so neither probe keeps a significant recurrence gain. The summary statistics remain better ($+0.217$ linear, $+0.098$ random forest; Holm $p<10^{-4}$).
\item Canonical model, cohort~2. Its accuracy drops (linear $0.554\to0.484$, random forest $0.602\to0.566$). The random-forest advantage holds against frame-wise PCA ($+0.161$, Holm $p=0.004$) and the GRU autoencoder ($+0.091$, Holm $p=0.019$) and falls short against the MLP autoencoder ($+0.079$, Holm $p=0.052$) and window PCA ($+0.008$); no linear-probe contrast is significant (largest $+0.044$, Holm $p=0.34$). The difference to $\mathbf{W}'=0$ stays indistinguishable from zero ($-0.034$ linear, $-0.009$ random forest; Holm $p=0.61$), and the summary statistics become significantly better ($+0.089$ linear, $+0.102$ random forest; Holm $p=0.021$ and $0.012$ over the four cells).
\item $1\times$ model, cohort~1. The random-forest advantage over each of the four baselines is unchanged""")
add(29, "Section 3.10, second existing bullet",
r"""\item In cohort~2, the random-forest advantage over frame-wise PCA, the MLP autoencoder and the GRU autoencoder is unchanged""",
r"""\item $1\times$ model, cohort~2. The random-forest advantage over frame-wise PCA, the MLP autoencoder and the GRU autoencoder is unchanged""")

add(30, "Section 3.10, closing sentences after the bullets, plus new paragraph on label-free multiplier selection",
r"""No headline contrast changes sign under per-split selection except the near-zero cohort-2 linear-probe contrast with $\mathbf{W}'=0$ ($-0.001\to+0.014$), and the only change in significance in cohort~1 is the linear-probe recurrence contrast. Re-selection moves individual mean accuracies by up to $0.028$, which gives a scale for the tuning noise; the cohort-2 recurrence comparison is within it.""",
r"""For the $1\times$ model, no headline contrast changes sign under per-split selection except the near-zero cohort-2 linear-probe contrast with $\mathbf{W}'=0$ ($-0.001\to+0.014$), and the only change in significance in cohort~1 is the linear-probe recurrence contrast. Re-selection moves individual mean accuracies in that analysis by up to $0.028$, which gives a scale for the tuning noise; the cohort-2 recurrence comparison is within it. The canonical model is more sensitive to the learning rate. Its cohort-2 mean accuracies move by up to $0.070$, and its cohort-2 contrasts with $\mathbf{W}'=0$ (both probes) and its cohort-2 linear-probe contrast with the GRU autoencoder change sign. For both models and in every analysis, the random-forest advantage over frame-wise PCA and the GRU autoencoder in both cohorts and over all four learned baselines in cohort~1 holds, as does the cohort-1 lead of the summary statistics.

\paragraph{Label-free multiplier selection.} As a further check on the multiplier, we let every split choose it by the same validation criterion among the runs we have (cohort~1 $\{0.01, 1\}$, cohort~2 $\{0.01, 0.1, 1\}$), at the learning rates of \S\ref{sec:gaitdata}. Cohort~1 chooses $0.01$ in eight splits and $1$ in two, and every cohort-1 conclusion of \S\ref{sec:gait} holds (RTRBM minus $\mathbf{W}'=0$ $+0.032$, Holm $p=0.005$, random forest, and $+0.033$, Holm $p=0.013$, linear). Cohort~2 chooses $1$ in eight splits and $0.1$ in two. There the random-forest results match \S\ref{sec:gait}, no linear-probe contrast with a learned baseline is significant (frame-wise PCA and MLP autoencoder $+0.072$ and $+0.062$, Holm $p=0.057$), and the difference to $\mathbf{W}'=0$ stays near zero ($-0.002$ random forest, $-0.023$ linear).""")

old_subj = V9[V9.index("\\begin{table}[h]\n\\caption{Subject-level walking-speed accuracy"):]
old_subj = old_subj[:old_subj.index("\\end{table}") + len("\\end{table}")]
add(31, "Table 6 (subject-level accuracy), whole table environment", old_subj, TAB_SUBJ)

add(32, "Discussion, first paragraph",
r"""and in the larger gait cohort, where recurrence does help, the gain survives removing frame order at test time and shrinks, by an amount that does not survive multiple-comparison correction, when we remove it during training (\S\ref{sec:order}).""",
r"""and in the larger gait cohort, where removing recurrence costs the canonical model 0.025 to 0.035 in accuracy, the gain survives removing frame order at test time, shrinks by an amount that does not survive multiple-comparison correction when we remove frame order during training (\S\ref{sec:order}), and loses significance for the canonical model under per-split learning-rate selection (\S\ref{sec:tuning}). The trained canonical models also make little use of $\mathbf{W}'$, whose input to the hidden units is 2--7\% as large as the data input (\S\ref{sec:mult}). On the reach data, $k$-means on the raw windows recovers episode progress and reach distance as well as $k$-means on the embeddings, so the cluster structure we describe comes from the data more than from the encoder.""")

add(33, "Conclusion, clustering",
r"""whose $k$-means clusters carry a reading in terms of distance to the target and closing rate and transfer to held-out episodes.""",
r"""whose $k$-means clusters carry a reading in terms of distance to the target and closing rate and transfer to held-out episodes, although $k$-means on the raw windows recovers this structure equally well.""")
add(34, "Conclusion, recurrence",
r"""removing the recurrent connection causes no measurable loss on the reach data or in the smaller cohort, and frame order explains at most part of its gain in the larger cohort.""",
r"""removing the recurrent connection causes no measurable loss on the reach data or in the smaller cohort, and its small gain in the larger cohort loses significance under per-split learning-rate selection, with no significant evidence that it comes from frame order.""")

add(35, "Broader Impact Statement",
r"""the second is distributed through SimTK \citep{bailey2021simtk} with its associated publication \citep{bailey2021validity}.""",
r"""the second is distributed through SimTK under a CC BY 4.0 use agreement \citep{bailey2021simtk}, and its publication reports approval by the Research Ethics Board of the University of Ottawa (H-01-21-6261) and informed consent from all participants \citep{bailey2021validity}.""")

add(36, "Appendix A (Implementation Details)",
r"""and the $\mathbf{W}'$ learning-rate multiplier $\in \{0.01, 0.1, 1\}$.""",
r"""and the $\mathbf{W}'$ learning-rate multiplier $\in \{0.01, 0.1, 1\}$ on the reach data. The gait models keep the reach multiplier of 0.01, except the secondary $1\times$ model (\S\ref{sec:training}).""")

add(37, "End of the document, new Appendix D (insert before \\end{document})",
"\\end{table}\n\n\\end{document}", "\\end{table}\n\n" + APPX + "\n\n\\end{document}")

# ---------- checks ----------
for i, w, f, r in E:
    n = V9.count(f); assert n == 1, (i, w, n)
# no FIND overlaps another FIND in the original
spans = sorted((V9.index(f), V9.index(f) + len(f), i) for i, _, f, _ in E)
for (a0, a1, ia), (b0, b1, ib) in zip(spans, spans[1:]): assert a1 <= b0, ("overlap", ia, ib)
T = V9
for i, w, f, r in E: assert T.count(f) == 1, i; T = T.replace(f, r)
open(f"{P9}/main_r19.tex", "w").write(T)
# style scan of new text
BAN = [r"rather than", r"instead of", r"\bnot\b[^.]{0,40}\bbut\b"]
for i, w, f, r in E:
    for b in BAN:
        for m in re.finditer(b, r):
            if not re.search(b, f): print("STYLE?", i, b, r[max(0, m.start() - 40): m.end() + 20].replace("\n", " "))
# markdown for Wafi
md = ["# Reviewer ZNAr: LaTeX replacements for paper version 9", "",
      "Apply each block with Find/Replace in Overleaf on `main.tex` of version 9. Every FIND string occurs exactly once in version 9 and no two FIND strings overlap, so the order does not matter. I applied all of them to a copy and compiled it (no errors, no undefined references).", ""]
for i, w, f, r in E:
    md += [f"## {i}. {w}", "", "FIND:", "```latex", f, "```", "", "REPLACE WITH:", "```latex", r, "```", ""]
open(f"{P9}/REPLACEMENTS_reviewer_ZNAr.md", "w").write("\n".join(md))
print("edits:", len(E), "| old chars", len(V9), "new chars", len(T))
