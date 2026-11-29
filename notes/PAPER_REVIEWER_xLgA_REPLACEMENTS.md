# Reviewer xLgA: LaTeX replacements for version 12

Every FIND string occurs exactly once in version 12 and no two overlap. Applied together, the paper compiles with no errors, undefined references or overfull boxes. Numbers come from out/r20_variance.json (variance runs) and out/r21_audit_t1.txt / t2.txt (gradient checks).

## 1. Abstract

Why: States the fixed-variance result (point 6).

FIND:
```latex
and than three of the four baselines in a cohort of 14 subjects.
```

REPLACE WITH:
```latex
and than three of the four baselines in a cohort of 14 subjects. Freezing the learned variance shrinks this advantage in the larger cohort and removes it in the smaller one.
```

## 2. Introduction, new paragraph after the last introduction paragraph

Why: States the contributions relative to prior work and the practical advantage (requested changes 2 and additional comments).

FIND:
```latex
We then test what the recurrent connection itself contributes (\S\ref{sec:wprime}, \S\ref{sec:order}).
```

REPLACE WITH:
```latex
We then test what the recurrent connection itself contributes (\S\ref{sec:wprime}, \S\ref{sec:order}).

Relative to earlier work on temporal RBMs, which generates, predicts or fills in motion-capture sequences, this paper makes three contributions. First, it turns the RTRBM into an unsupervised window encoder for biomechanical signals, with a learned per-feature variance and a training schedule that keeps it stable. Second, it provides an implementation in Learnergy and SIT-FUSE whose training gradients we verify against exact maximum likelihood (Appendix~\ref{app:verify}). Third, it measures what the recurrence and the learned variance each contribute, against PCA, autoencoder and summary-statistics baselines on simulated reaching and two gait cohorts. In practice, the encoder yields a compact 64-dimensional window embedding that a random-forest probe classifies more accurately than PCA and autoencoder embeddings on gait. This advantage depends on the learned variance more than on the recurrence, and per-channel summary statistics classify walking speed at least as well.
```

## 3. Section 2.8, Verification paragraph

Why: Points to the new appendix and states precisely what was verified (requested change 4); the old wording said 'equals' also for the learned-variance model, where the check uses sampled exact draws.

FIND:
```latex
\paragraph{Verification.} We checked the training gradients against exact maximum likelihood on enumerable models. With the exact negative-phase expectation, the contrastive-divergence surrogate used by the code equals the automatic-differentiation gradient of the exact sequence log-likelihood, taken through the recurrent chain of the learned-variance model. The conditionals implied by the joint energy equal those the classes sample from.
```

REPLACE WITH:
```latex
\paragraph{Verification.} We checked the training gradients against exact maximum likelihood on models small enough to enumerate (Appendix~\ref{app:verify}). For the Bernoulli model, the gradient of the training objective used by the code equals the gradient of the exact sequence log-likelihood to machine precision; for the learned-variance model, the two agree to within the sampling error of the negative phase (cosine similarity $1.00000$ for every parameter). Both gradients include the path through the recurrent chain. The conditionals implied by the joint energy equal those the classes sample from.
```

## 4. Section 3.4 (W'=0 ablation), confidence-interval statement

Why: Corrects the bound pointed out by the reviewer (requested change 3). The difference is W'=0 minus canonical, so a benefit of W' is a positive difference and its bound is the upper limit 14.6 (14.6/539.5 = 2.7%). The median R^2 bound (0.005) was already correct.

FIND:
```latex
we can exclude a benefit of $\mathbf{W}'$ larger than about 19 units of test MSE (3.5\%) or 0.005 in median $R^2$ at this sample size.
```

REPLACE WITH:
```latex
we can exclude a benefit of $\mathbf{W}'$ larger than 14.6 units of test MSE (2.7\%) or 0.005 in median $R^2$ at this sample size.
```

## 5. Section 3.9, new paragraph after the summary-statistics paragraph

Why: Learned variance versus recurrence (point 6).

FIND:
```latex
and we ran this comparison after seeing the other results.
```

REPLACE WITH:
```latex
and we ran this comparison after seeing the other results.

\paragraph{Learned variance versus recurrence.} To separate the two parts of the model, we retrained the canonical and $\mathbf{W}'=0$ models with $\boldsymbol{\sigma}$ fixed at 1 for all 30 epochs and everything else unchanged, on the reach data and in both gait cohorts (Appendix~\ref{app:variance}). With fixed variance, removing $\mathbf{W}'$ changes no probe in any dataset (Holm $p\ge0.11$). Learning the variance raises the random-forest accuracy of the recurrent model by $0.039$ in cohort~1 (95\% CI $[+0.018,+0.060]$, Holm $p=0.001$) and by $0.129$ in cohort~2 ($[+0.078,+0.185]$, Holm $p=0.002$). With fixed variance, the advantage over window PCA vanishes in cohort~1 ($+0.001$) and reverses in cohort~2 ($-0.095$, Holm $p=0.007$). The random-forest advantage on gait therefore depends largely on the learned variance, and under fixed variance the recurrence adds nothing detectable. The learned variance does not improve every probe; both fixed-variance models are better on reach joint speed ($+0.125$ and $+0.085$) and on the cohort-1 linear probe ($+0.037$ and $+0.050$; Holm $p\le0.03$ for all four). These runs keep the learning rates selected for the learned-variance models.
```

## 6. Discussion, end of first paragraph

Why: Connects the discussion of recurrence to the variance result.

FIND:
```latex
and do not support the claim that its recurrent structure makes it competitive.
```

REPLACE WITH:
```latex
and do not support the claim that its recurrent structure makes it competitive. A fixed-variance control points to the learned variance as the main source of the gait advantage (\S\ref{sec:gait}).
```

## 7. Conclusion

Why: Adds the variance result.

FIND:
```latex
but not better than per-channel summary statistics;
```

REPLACE WITH:
```latex
but not better than per-channel summary statistics, and fixing the variance shrinks or removes this advantage;
```

## 8. Appendix A, pointer to the new configuration appendix

Why: Complete experimental configuration (additional comments, reproducibility); the table itself goes in a new last appendix so that existing table numbers do not change.

FIND:
```latex
still overlaps their test sets (\S\ref{sec:tuning}).
```

REPLACE WITH:
```latex
still overlaps their test sets (\S\ref{sec:tuning}). Appendix~\ref{app:config} lists the full configuration.
```

## 9. End of document, three new appendices (insert before \end{document})

Why: Variance-versus-recurrence table (point 6), training objective, gradient and verification details (requested change 4), and the configuration table (reproducibility).

FIND:
```latex
\end{table}

\end{document}
```

REPLACE WITH:
```latex
\end{table}

\section{Learned Variance versus Recurrence}
\label{app:variance}

Table~\ref{tab:variance} crosses the two components of the model. The fixed-variance runs are the canonical and $\mathbf{W}'=0$ configurations with $\boldsymbol{\sigma}$ frozen at 1 for all 30 epochs; class, initialization, learning rate, schedule, data and splits are unchanged. With per-epoch seeding, a run with $\boldsymbol{\sigma}$ frozen for 30 epochs and a run with $\boldsymbol{\sigma}$ frozen for 15 epochs have identical training and validation errors for the first 15 epochs, so the two settings differ only in the updates of $\boldsymbol{\sigma}$. Contrasts use the subject- and episode-level inference of \S\ref{sec:inference}, with Holm correction over the probes of each dataset.

\begin{table}[H]
\caption{The four combinations of variance (learned, or fixed at $\sigma=1$) and recurrence ($\mathbf{W}'$ learning-rate multiplier $\times0.01$, or $\mathbf{W}'=0$), as means over the ten splits of each dataset. Reach columns give the test $R^2$ of the ridge probes and the median per-channel $R^2$ of the reconstruction; gait columns give walking-speed accuracy. The fixed-variance runs keep the learning rates selected for the learned-variance models, which favours the learned variance in reconstruction; with its own learning rate, the fixed-variance model of \S\ref{sec:modelcomp} reaches a median $R^2$ of 0.57.}
\label{tab:variance}
\begin{center}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & & \multicolumn{4}{c}{Reach} & \multicolumn{2}{c}{Cohort 1} & \multicolumn{2}{c}{Cohort 2} \\
Variance & $\mathbf{W}'$ & Progress & Reach trend & Joint speed & Median $R^2$ & Linear & Random forest & Linear & Random forest \\
\midrule
learned & $\times0.01$ & 0.786 & 0.365 & 0.790 & 0.608 & 0.496 & 0.542 & 0.554 & 0.602 \\
learned & $0$ & 0.779 & 0.376 & 0.825 & 0.615 & 0.470 & 0.515 & 0.518 & 0.591 \\
fixed ($\sigma=1$) & $\times0.01$ & 0.751 & 0.411 & 0.915 & 0.423 & 0.532 & 0.508 & 0.520 & 0.461 \\
fixed ($\sigma=1$) & $0$ & 0.743 & 0.399 & 0.909 & 0.415 & 0.518 & 0.514 & 0.501 & 0.492 \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}

\section{Training Objective and Gradient Verification}
\label{app:verify}

For a window $\mathbf{v}_{1:T}$, the RTRBM factorizes the likelihood as $p(\mathbf{v}_{1:T}) = \prod_{t=1}^{T} p(\mathbf{v}_t \mid \hat{\mathbf{h}}_{t-1})$, where $\hat{\mathbf{h}}_0 = \mathbf{h}_0$ and $\hat{\mathbf{h}}_t = \sigma\big(\tilde{\mathbf{b}}_t + \mathbf{W}^{\top}(\mathbf{v}_t/\boldsymbol{\sigma}^2)\big)$ is a deterministic function of the data and the parameters $\theta$. Each factor is a Gaussian RBM with hidden bias $\tilde{\mathbf{b}}_t$ (Eq.~\ref{eq:rtrbm_bias}), $p(\mathbf{v}_t \mid \hat{\mathbf{h}}_{t-1}) = \exp\big(-F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1})\big)/Z(\hat{\mathbf{h}}_{t-1})$, with free energy
\begin{equation}
F(\mathbf{v};\hat{\mathbf{h}}_{t-1}) = \sum_i \frac{(v_i - a_i)^2}{2\sigma_i^2} - \sum_j \log\Big(1 + \exp\big(\tilde{b}_{t,j} + \textstyle\sum_i W_{ij} v_i/\sigma_i^2\big)\Big).
\label{eq:free_energy}
\end{equation}
The training objective is the negative log-likelihood $\mathcal{L}(\theta) = \sum_t \big[F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) + \log Z(\hat{\mathbf{h}}_{t-1})\big]$. Because $\nabla_\theta \log Z(\hat{\mathbf{h}}_{t-1}) = -\mathbb{E}_{\mathbf{v}\sim p(\cdot\mid\hat{\mathbf{h}}_{t-1})}\big[\nabla_\theta F(\mathbf{v};\hat{\mathbf{h}}_{t-1})\big]$,
\begin{equation}
\nabla_\theta \mathcal{L} = \sum_{t=1}^{T} \Big( \nabla_\theta F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) - \mathbb{E}_{\mathbf{v}\sim p(\cdot\mid\hat{\mathbf{h}}_{t-1})}\big[\nabla_\theta F(\mathbf{v};\hat{\mathbf{h}}_{t-1})\big] \Big),
\label{eq:nll_grad}
\end{equation}
where $\nabla_\theta$ is the total derivative, including the path through $\hat{\mathbf{h}}_{t-1}$ (backpropagation through time). The code minimizes the surrogate $C(\theta) = \sum_t \big[F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) - F(\tilde{\mathbf{v}}_t;\hat{\mathbf{h}}_{t-1})\big]$ with the negative sample $\tilde{\mathbf{v}}_t$ held fixed (stop-gradient). If $\tilde{\mathbf{v}}_t$ is an exact draw from $p(\cdot\mid\hat{\mathbf{h}}_{t-1})$, $\nabla_\theta C$ is an unbiased estimate of Eq.~\ref{eq:nll_grad}; CD-1 replaces the exact draw by one Gibbs step started at $\mathbf{v}_t$ (\S\ref{sec:training}). The Bernoulli model has the same structure with the Bernoulli free energy.

Table~\ref{tab:verify} reports the checks. For the Bernoulli model, we compute the exact log-likelihood and the negative-phase expectation by enumerating all visible configurations. For the learned-variance model, we compute $Z$ in closed form by enumerating the hidden configurations and integrating over the Gaussian visible units, and we estimate the negative phase from $4\times10^5$ exact draws of $p(\mathbf{v}\mid\hat{\mathbf{h}}_{t-1})$. Exact CD-1 gradients differ from the maximum-likelihood gradient (cosine similarity 0.80 to 1.00 across the parameters of the learned-variance model), which is the expected bias of CD-1.

\begin{table}[H]
\caption{Gradient checks on enumerable models (double precision). Differences are maximum absolute differences over all entries of all parameter tensors; cosine is the smallest cosine similarity over the parameter tensors. Rows marked (MC) compare an average over sampled draws with an exact expectation, so their differences reflect sampling error.}
\label{tab:verify}
\begin{center}
\small
\begin{tabular}{p{0.56\linewidth}p{0.38\linewidth}}
\toprule
Check & Result \\
\midrule
\multicolumn{2}{l}{\textit{Bernoulli RTRBM, $n_v=n_h=3$, $T=4$}} \\
Training-objective gradient with the exact negative phase vs.\ exact log-likelihood gradient & difference $4.4\times10^{-16}$ \\
Mean of sampled CD-1 gradients (code path) vs.\ exact CD-1 expectation (MC) & cosine 1.0000, difference 0.006 \\
\midrule
\multicolumn{2}{l}{\textit{Learned-variance RTRBM, $n_v=n_h=4$, $T=4$}} \\
Free energy computed by the class vs.\ brute-force enumeration & difference $2.2\times10^{-10}$ \\
$p(\mathbf{h}\mid\mathbf{v})$ and mean of $p(\mathbf{v}\mid\mathbf{h})$ from the class vs.\ from the joint energy & differences $3.0\times10^{-11}$, $2.2\times10^{-16}$ \\
Training-objective gradient with $4\times10^5$ exact negative draws vs.\ exact log-likelihood gradient (MC) & cosine 1.00000, difference 0.008 (largest entry 25.1) \\
CD-1 code path vs.\ an independent CD-1 implementation, $4\times10^5$ draws (MC) & cosine 1.00000, difference 0.025 (largest entry 9.2) \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

\section{Experimental Configuration}
\label{app:config}

Table~\ref{tab:config} lists the configuration of every model, dataset and readout.

\begin{table}[H]
\caption{Experimental configuration.}
\label{tab:config}
\begin{center}
\small
\begin{tabular}{p{0.24\linewidth}p{0.70\linewidth}}
\toprule
Reach data & \texttt{myoArmReachFixed-v0}, 100 episodes of 151 steps, 80 channels; windows $T=20$, stride 1; 70/15/15 episodes; seeds 1--10 \\
Gait data & Cohort~1, 57 subjects, 66 channels, 60\,Hz, 70/15/15 subjects, splits 11--20; cohort~2, 14 subjects, 18 channels, 60\,Hz, 10/2/2 subjects, splits 1--10; non-overlapping windows $T=30$ \\
Scaling & Per-channel standardization fit on the training units (min--max scaling for the Bernoulli model) \\
RTRBM & $n_h=64$; $\mathbf{W},\mathbf{W}'\sim\mathcal{N}(0,0.01^2)$, $\mathbf{a},\mathbf{b},\mathbf{h}_0=\mathbf{0}$, $\boldsymbol{\sigma}=\mathbf{1}$; SGD without momentum or weight decay, batch 32, 30 epochs, $\boldsymbol{\sigma}$ frozen for epochs 1--15; CD-1 with a sampled negative particle; global gradient-norm clipping at 1.0; $\sigma_i$ clamped to $[0.1, 10]$; embedding is the time mean of the hidden probabilities \\
RTRBM learning rates & Reach 1.0 (learned variance), 0.3 (fixed variance), 0.1 (Bernoulli); gait 0.1 (cohort~1), 0.3 (cohort~2); $\mathbf{W}'$ and $\mathbf{h}_0$ multiplier 0.01 (canonical) or 1 (secondary gait model); $\mathbf{W}'=0$ models keep $\mathbf{W}'$ at zero and frozen \\
Baselines & Window PCA, 64 components on the flattened window; frame-wise PCA, $\min(64, n_v)$ components per frame, time mean; frame-wise autoencoder $n_v$--64--$n_v$ with a tanh code, time mean; causal GRU autoencoder with 64 units and a linear readout, time mean of the states; autoencoders trained with Adam, learning rate $10^{-3}$, batch 32, 30 epochs, squared error; summary statistics, per-channel mean, standard deviation, minimum and maximum \\
Readouts & $k$-means with $k=10$ and 20 restarts; reach probes are ridge regressions (penalty 1.0); gait probes are logistic regression ($C=1$) and a random forest (40 trees, fit on every fourth training window); all on standardized embeddings \\
Hardware & CPU \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

\end{document}
```
