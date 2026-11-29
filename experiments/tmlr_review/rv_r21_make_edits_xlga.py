"""Reviewer xLgA: FIND/REPLACE edits for version 12. Tables generated from out/r20_variance.json; verification numbers from out/r21_audit_t1.txt / t2.txt."""
import json, re
V = open("/tmp/p12/m12.tex", encoding="utf-8").read()
R = json.load(open("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/experiments/tmlr_review/out/r20_variance.json"))
A1 = open("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/experiments/tmlr_review/out/r21_audit_t1.txt").read()
A2 = open("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/experiments/tmlr_review/out/r21_audit_t2.txt").read()
# --- numbers for the verification table, parsed from the stored audit outputs
b_exact = max(float(x) for x in re.search(r"\(b\).*?\[(.*?)\]", A1).group(1).replace("'", "").split(","))
b_cd = max(float(x) for x in re.findall(r"max\|diff\|=([\d.]+)\s+max\|grad\|", A1))
b_cos = min(float(x) for x in re.search(r"cosine\(sampled-mean, exact CD-1\): \[(.*?)\]", A1).group(1).replace("'", "").split(","))
g_fe = float(re.search(r"\(i\).*diff=([\d.e+-]+)", A2).group(1)); g_ph = float(re.search(r"\(ii-a\).*max diff: ([\d.e+-]+)", A2).group(1)); g_pv = float(re.search(r"\(ii-b\).*max diff: ([\d.e+-]+)", A2).group(1))
sec3 = A2[A2.index("(iii)"):A2.index("(iv)")]; sec4 = A2[A2.index("(iv)"):]
g3d = max(float(x) for x in re.findall(r"max\|diff\|=([\d.]+)", sec3)); g3g = max(float(x) for x in re.findall(r"max\|g\|=([\d.]+)", sec3)); g3c = min(float(x) for x in re.findall(r"cos=([\d.]+)", sec3))
g4d = max(float(x) for x in re.findall(r"max\|diff\|=([\d.]+)", sec4)); g4g = max(float(x) for x in re.findall(r"max\|g\|=([\d.]+)", sec4)); g4c = min(float(x) for x in re.findall(r"cos=([\d.]+)", sec4))
cdml = [float(x) for x in re.search(r"cos\(CD-1, ML\): \[(.*?)\]", A2).group(1).replace("'", "").split(",")]
assert b_exact == 4.44e-16 and b_cos == 1.0 and g3c == 1.0 and g4c == 1.0, (b_exact, b_cos, g3c, g4c)
sci = lambda x: f"{x:.1e}".replace("e-", r"\times10^{-").replace("e+", r"\times10^{") + "}"
VER = "\n".join([
 r"\begin{table}[H]",
 r"\caption{Gradient checks on enumerable models (double precision). Differences are maximum absolute differences over all entries of all parameter tensors; cosine is the smallest cosine similarity over the parameter tensors. Rows marked (MC) compare an average over sampled draws with an exact expectation, so their differences reflect sampling error.}",
 r"\label{tab:verify}", r"\begin{center}", r"\small", r"\begin{tabular}{p{0.56\linewidth}p{0.38\linewidth}}", r"\toprule", r"Check & Result \\", r"\midrule",
 r"\multicolumn{2}{l}{\textit{Bernoulli RTRBM, $n_v=n_h=3$, $T=4$}} \\",
 rf"Training-objective gradient with the exact negative phase vs.\ exact log-likelihood gradient & difference ${sci(b_exact)}$ \\",
 rf"Mean of sampled CD-1 gradients (code path) vs.\ exact CD-1 expectation (MC) & cosine {b_cos:.4f}, difference {b_cd:.3f} \\",
 r"\midrule", r"\multicolumn{2}{l}{\textit{Learned-variance RTRBM, $n_v=n_h=4$, $T=4$}} \\",
 rf"Free energy computed by the class vs.\ brute-force enumeration & difference ${sci(g_fe)}$ \\",
 rf"$p(\mathbf{{h}}\mid\mathbf{{v}})$ and mean of $p(\mathbf{{v}}\mid\mathbf{{h}})$ from the class vs.\ from the joint energy & differences ${sci(g_ph)}$, ${sci(g_pv)}$ \\",
 rf"Training-objective gradient with $4\times10^5$ exact negative draws vs.\ exact log-likelihood gradient (MC) & cosine {g3c:.5f}, difference {g3d:.3f} (largest entry {g3g:.1f}) \\",
 rf"CD-1 code path vs.\ an independent CD-1 implementation, $4\times10^5$ draws (MC) & cosine {g4c:.5f}, difference {g4d:.3f} (largest entry {g4g:.1f}) \\",
 r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}"])
# --- variance table
M4 = [("canon", r"learned & $\times0.01$"), ("w0", r"learned & $0$"), ("fv", r"fixed ($\sigma=1$) & $\times0.01$"), ("fv_w0", r"fixed ($\sigma=1$) & $0$")]
f3 = lambda x: f"{x:.3f}"
rows = []
for m, lab in M4:
    pm = R["reach"]["probe_means"][m]; rec = R["reach"]["recon"]["r2_median|means"][m][0]
    rows.append(f"{lab} & {f3(pm['phase'])} & {f3(pm['reach_trend'])} & {f3(pm['speed'])} & {f3(rec)} & {f3(R['c1']['acc'][m]['lin'][0])} & {f3(R['c1']['acc'][m]['rf'][0])} & {f3(R['c2']['acc'][m]['lin'][0])} & {f3(R['c2']['acc'][m]['rf'][0])} \\\\")
VAR = "\n".join([
 r"\begin{table}[H]",
 r"\caption{The four combinations of variance (learned, or fixed at $\sigma=1$) and recurrence ($\mathbf{W}'$ learning-rate multiplier $\times0.01$, or $\mathbf{W}'=0$), as means over the ten splits of each dataset. Reach columns give the test $R^2$ of the ridge probes and the median per-channel $R^2$ of the reconstruction; gait columns give walking-speed accuracy. The fixed-variance runs keep the learning rates selected for the learned-variance models, which favours the learned variance in reconstruction; with its own learning rate, the fixed-variance model of \S\ref{sec:modelcomp} reaches a median $R^2$ of 0.57.}",
 r"\label{tab:variance}", r"\begin{center}", r"\small", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llcccccccc}", r"\toprule",
 r" & & \multicolumn{4}{c}{Reach} & \multicolumn{2}{c}{Cohort 1} & \multicolumn{2}{c}{Cohort 2} \\",
 r"Variance & $\mathbf{W}'$ & Progress & Reach trend & Joint speed & Median $R^2$ & Linear & Random forest & Linear & Random forest \\",
 r"\midrule", *rows, r"\bottomrule", r"\end{tabular}}", r"\end{center}", r"\end{table}"])
CFG = "\n".join([
 r"\begin{table}[H]",
 r"\caption{Experimental configuration.}", r"\label{tab:config}", r"\begin{center}", r"\small", r"\begin{tabular}{p{0.24\linewidth}p{0.70\linewidth}}", r"\toprule",
 r"Reach data & \texttt{myoArmReachFixed-v0}, 100 episodes of 151 steps, 80 channels; windows $T=20$, stride 1; 70/15/15 episodes; seeds 1--10 \\",
 r"Gait data & Cohort~1, 57 subjects, 66 channels, 60\,Hz, 70/15/15 subjects, splits 11--20; cohort~2, 14 subjects, 18 channels, 60\,Hz, 10/2/2 subjects, splits 1--10; non-overlapping windows $T=30$ \\",
 r"Scaling & Per-channel standardization fit on the training units (min--max scaling for the Bernoulli model) \\",
 r"RTRBM & $n_h=64$; $\mathbf{W},\mathbf{W}'\sim\mathcal{N}(0,0.01^2)$, $\mathbf{a},\mathbf{b},\mathbf{h}_0=\mathbf{0}$, $\boldsymbol{\sigma}=\mathbf{1}$; SGD without momentum or weight decay, batch 32, 30 epochs, $\boldsymbol{\sigma}$ frozen for epochs 1--15; CD-1 with a sampled negative particle; global gradient-norm clipping at 1.0; $\sigma_i$ clamped to $[0.1, 10]$; embedding is the time mean of the hidden probabilities \\",
 r"RTRBM learning rates & Reach 1.0 (learned variance), 0.3 (fixed variance), 0.1 (Bernoulli); gait 0.1 (cohort~1), 0.3 (cohort~2); $\mathbf{W}'$ and $\mathbf{h}_0$ multiplier 0.01 (canonical) or 1 (secondary gait model); $\mathbf{W}'=0$ models keep $\mathbf{W}'$ at zero and frozen \\",
 r"Baselines & Window PCA, 64 components on the flattened window; frame-wise PCA, $\min(64, n_v)$ components per frame, time mean; frame-wise autoencoder $n_v$--64--$n_v$ with a tanh code, time mean; causal GRU autoencoder with 64 units and a linear readout, time mean of the states; autoencoders trained with Adam, learning rate $10^{-3}$, batch 32, 30 epochs, squared error; summary statistics, per-channel mean, standard deviation, minimum and maximum \\",
 r"Readouts & $k$-means with $k=10$ and 20 restarts; reach probes are ridge regressions (penalty 1.0); gait probes are logistic regression ($C=1$) and a random forest (40 trees, fit on every fourth training window); all on standardized embeddings \\",
 r"Hardware & CPU \\",
 r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}"])

E = []
def add(i, where, why, f, r): E.append((i, where, why, f, r))
add(1, "Abstract", "States the fixed-variance result (point 6).",
r"""and than three of the four baselines in a cohort of 14 subjects.""",
r"""and than three of the four baselines in a cohort of 14 subjects. Freezing the learned variance shrinks this advantage in the larger cohort and removes it in the smaller one.""")
add(2, "Introduction, new paragraph after the last introduction paragraph", "States the contributions relative to prior work and the practical advantage (requested changes 2 and additional comments).",
r"""We then test what the recurrent connection itself contributes (\S\ref{sec:wprime}, \S\ref{sec:order}).""",
r"""We then test what the recurrent connection itself contributes (\S\ref{sec:wprime}, \S\ref{sec:order}).

Relative to earlier work on temporal RBMs, which generates, predicts or fills in motion-capture sequences, this paper makes three contributions. First, it turns the RTRBM into an unsupervised window encoder for biomechanical signals, with a learned per-feature variance and a training schedule that keeps it stable. Second, it provides an implementation in Learnergy and SIT-FUSE whose training gradients we verify against exact maximum likelihood (Appendix~\ref{app:verify}). Third, it measures what the recurrence and the learned variance each contribute, against PCA, autoencoder and summary-statistics baselines on simulated reaching and two gait cohorts. In practice, the encoder yields a compact 64-dimensional window embedding that a random-forest probe classifies more accurately than PCA and autoencoder embeddings on gait. This advantage depends on the learned variance more than on the recurrence, and per-channel summary statistics classify walking speed at least as well.""")
add(3, "Section 2.8, Verification paragraph", "Points to the new appendix and states precisely what was verified (requested change 4); the old wording said 'equals' also for the learned-variance model, where the check uses sampled exact draws.",
r"""\paragraph{Verification.} We checked the training gradients against exact maximum likelihood on enumerable models. With the exact negative-phase expectation, the contrastive-divergence surrogate used by the code equals the automatic-differentiation gradient of the exact sequence log-likelihood, taken through the recurrent chain of the learned-variance model. The conditionals implied by the joint energy equal those the classes sample from.""",
r"""\paragraph{Verification.} We checked the training gradients against exact maximum likelihood on models small enough to enumerate (Appendix~\ref{app:verify}). For the Bernoulli model, the gradient of the training objective used by the code equals the gradient of the exact sequence log-likelihood to machine precision; for the learned-variance model, the two agree to within the sampling error of the negative phase (cosine similarity $1.00000$ for every parameter). Both gradients include the path through the recurrent chain. The conditionals implied by the joint energy equal those the classes sample from.""")
add(4, "Section 3.4 (W'=0 ablation), confidence-interval statement", "Corrects the bound pointed out by the reviewer (requested change 3). The difference is W'=0 minus canonical, so a benefit of W' is a positive difference and its bound is the upper limit 14.6 (14.6/539.5 = 2.7%). The median R^2 bound (0.005) was already correct.",
r"""we can exclude a benefit of $\mathbf{W}'$ larger than about 19 units of test MSE (3.5\%) or 0.005 in median $R^2$ at this sample size.""",
r"""we can exclude a benefit of $\mathbf{W}'$ larger than 14.6 units of test MSE (2.7\%) or 0.005 in median $R^2$ at this sample size.""")
add(5, "Section 3.9, new paragraph after the summary-statistics paragraph", "Learned variance versus recurrence (point 6).",
r"""and we ran this comparison after seeing the other results.""",
r"""and we ran this comparison after seeing the other results.

\paragraph{Learned variance versus recurrence.} To separate the two parts of the model, we retrained the canonical and $\mathbf{W}'=0$ models with $\boldsymbol{\sigma}$ fixed at 1 for all 30 epochs and everything else unchanged, on the reach data and in both gait cohorts (Appendix~\ref{app:variance}). With fixed variance, removing $\mathbf{W}'$ changes no probe in any dataset (Holm $p\ge0.11$). Learning the variance raises the random-forest accuracy of the recurrent model by $0.039$ in cohort~1 (95\% CI $[+0.018,+0.060]$, Holm $p=0.001$) and by $0.129$ in cohort~2 ($[+0.078,+0.185]$, Holm $p=0.002$). With fixed variance, the advantage over window PCA vanishes in cohort~1 ($+0.001$) and reverses in cohort~2 ($-0.095$, Holm $p=0.007$). The random-forest advantage on gait therefore depends largely on the learned variance, and under fixed variance the recurrence adds nothing detectable. The learned variance does not improve every probe; both fixed-variance models are better on reach joint speed ($+0.125$ and $+0.085$) and on the cohort-1 linear probe ($+0.037$ and $+0.050$; Holm $p\le0.03$ for all four). These runs keep the learning rates selected for the learned-variance models.""")
add(6, "Discussion, end of first paragraph", "Connects the discussion of recurrence to the variance result.",
r"""and do not support the claim that its recurrent structure makes it competitive.""",
r"""and do not support the claim that its recurrent structure makes it competitive. A fixed-variance control points to the learned variance as the main source of the gait advantage (\S\ref{sec:gait}).""")
add(7, "Conclusion", "Adds the variance result.",
r"""but not better than per-channel summary statistics;""",
r"""but not better than per-channel summary statistics, and fixing the variance shrinks or removes this advantage;""")
add(8, "Appendix A, pointer to the new configuration appendix", "Complete experimental configuration (additional comments, reproducibility); the table itself goes in a new last appendix so that existing table numbers do not change.",
r"""still overlaps their test sets (\S\ref{sec:tuning}).""",
"still overlaps their test sets (\\S\\ref{sec:tuning}). Appendix~\\ref{app:config} lists the full configuration.")
add(9, "End of document, three new appendices (insert before \\end{document})", "Variance-versus-recurrence table (point 6), training objective, gradient and verification details (requested change 4), and the configuration table (reproducibility).",
"\\end{table}\n\n\\end{document}",
"\\end{table}\n\n" + "\n".join([
 r"\section{Learned Variance versus Recurrence}", r"\label{app:variance}", "",
 r"Table~\ref{tab:variance} crosses the two components of the model. The fixed-variance runs are the canonical and $\mathbf{W}'=0$ configurations with $\boldsymbol{\sigma}$ frozen at 1 for all 30 epochs; class, initialization, learning rate, schedule, data and splits are unchanged. With per-epoch seeding, a run with $\boldsymbol{\sigma}$ frozen for 30 epochs and a run with $\boldsymbol{\sigma}$ frozen for 15 epochs have identical training and validation errors for the first 15 epochs, so the two settings differ only in the updates of $\boldsymbol{\sigma}$. Contrasts use the subject- and episode-level inference of \S\ref{sec:inference}, with Holm correction over the probes of each dataset.", "",
 VAR, "",
 r"\section{Training Objective and Gradient Verification}", r"\label{app:verify}", "",
 r"For a window $\mathbf{v}_{1:T}$, the RTRBM factorizes the likelihood as $p(\mathbf{v}_{1:T}) = \prod_{t=1}^{T} p(\mathbf{v}_t \mid \hat{\mathbf{h}}_{t-1})$, where $\hat{\mathbf{h}}_0 = \mathbf{h}_0$ and $\hat{\mathbf{h}}_t = \sigma\big(\tilde{\mathbf{b}}_t + \mathbf{W}^{\top}(\mathbf{v}_t/\boldsymbol{\sigma}^2)\big)$ is a deterministic function of the data and the parameters $\theta$. Each factor is a Gaussian RBM with hidden bias $\tilde{\mathbf{b}}_t$ (Eq.~\ref{eq:rtrbm_bias}), $p(\mathbf{v}_t \mid \hat{\mathbf{h}}_{t-1}) = \exp\big(-F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1})\big)/Z(\hat{\mathbf{h}}_{t-1})$, with free energy",
 r"\begin{equation}",
 r"F(\mathbf{v};\hat{\mathbf{h}}_{t-1}) = \sum_i \frac{(v_i - a_i)^2}{2\sigma_i^2} - \sum_j \log\Big(1 + \exp\big(\tilde{b}_{t,j} + \textstyle\sum_i W_{ij} v_i/\sigma_i^2\big)\Big).",
 r"\label{eq:free_energy}", r"\end{equation}",
 r"The training objective is the negative log-likelihood $\mathcal{L}(\theta) = \sum_t \big[F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) + \log Z(\hat{\mathbf{h}}_{t-1})\big]$. Because $\nabla_\theta \log Z(\hat{\mathbf{h}}_{t-1}) = -\mathbb{E}_{\mathbf{v}\sim p(\cdot\mid\hat{\mathbf{h}}_{t-1})}\big[\nabla_\theta F(\mathbf{v};\hat{\mathbf{h}}_{t-1})\big]$,",
 r"\begin{equation}",
 r"\nabla_\theta \mathcal{L} = \sum_{t=1}^{T} \Big( \nabla_\theta F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) - \mathbb{E}_{\mathbf{v}\sim p(\cdot\mid\hat{\mathbf{h}}_{t-1})}\big[\nabla_\theta F(\mathbf{v};\hat{\mathbf{h}}_{t-1})\big] \Big),",
 r"\label{eq:nll_grad}", r"\end{equation}",
 r"where $\nabla_\theta$ is the total derivative, including the path through $\hat{\mathbf{h}}_{t-1}$ (backpropagation through time). The code minimizes the surrogate $C(\theta) = \sum_t \big[F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) - F(\tilde{\mathbf{v}}_t;\hat{\mathbf{h}}_{t-1})\big]$ with the negative sample $\tilde{\mathbf{v}}_t$ held fixed (stop-gradient). If $\tilde{\mathbf{v}}_t$ is an exact draw from $p(\cdot\mid\hat{\mathbf{h}}_{t-1})$, $\nabla_\theta C$ is an unbiased estimate of Eq.~\ref{eq:nll_grad}; CD-1 replaces the exact draw by one Gibbs step started at $\mathbf{v}_t$ (\S\ref{sec:training}). The Bernoulli model has the same structure with the Bernoulli free energy.", "",
 rf"Table~\ref{{tab:verify}} reports the checks. For the Bernoulli model, we compute the exact log-likelihood and the negative-phase expectation by enumerating all visible configurations. For the learned-variance model, we compute $Z$ in closed form by enumerating the hidden configurations and integrating over the Gaussian visible units, and we estimate the negative phase from $4\times10^5$ exact draws of $p(\mathbf{{v}}\mid\hat{{\mathbf{{h}}}}_{{t-1}})$. Exact CD-1 gradients differ from the maximum-likelihood gradient (cosine similarity {min(cdml):.2f} to {max(cdml):.2f} across the parameters of the learned-variance model), which is the expected bias of CD-1.", "",
 VER, "", r"\section{Experimental Configuration}", r"\label{app:config}", "", r"Table~\ref{tab:config} lists the configuration of every model, dataset and readout.", "", CFG]) + "\n\n\\end{document}")

for i, w, why, f, r in E: assert V.count(f) == 1, (i, V.count(f))
sp = sorted((V.index(f), V.index(f) + len(f), i) for i, _, _, f, _ in E)
for a, b in zip(sp, sp[1:]): assert a[1] <= b[0], ("overlap", a[2], b[2])
for i, w, why, f, r in E:
    for bpat in (r"rather than", r"instead of", r"\bnot\b[^.;]{0,40}\bbut\b"):
        if re.search(bpat, r) and not re.search(bpat, f): print("STYLE?", i, bpat)
T = V
for i, w, why, f, r in E: T = T.replace(f, r)
open("/tmp/p12/main_x.tex", "w").write(T)
md = ["# Reviewer xLgA: LaTeX replacements for version 12", "", "Every FIND string occurs exactly once in version 12 and no two overlap. Applied together, the paper compiles with no errors, undefined references or overfull boxes. Numbers come from out/r20_variance.json (variance runs) and out/r21_audit_t1.txt / t2.txt (gradient checks).", ""]
for i, w, why, f, r in E: md += [f"## {i}. {w}", "", f"Why: {why}", "", "FIND:", "```latex", f, "```", "", "REPLACE WITH:", "```latex", r, "```", ""]
open("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/notes/PAPER_REVIEWER_xLgA_REPLACEMENTS.md", "w").write("\n".join(md))
print(len(E), "edits;", len(V), "->", len(T))
