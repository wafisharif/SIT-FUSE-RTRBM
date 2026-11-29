# Tightening pass on the Reviewer-xLgA additions (apply to version 13)

Only text added for xLgA is touched; nothing that answers a reviewer point is removed. Every FIND string occurs exactly once in version 13, no two overlap, and no replacement introduces a number that is not already in version 13. With all of them applied, the paper compiles with no errors, undefined references or overfull boxes.

## 1. Introduction, contributions paragraph

Why: The previous paragraph already lists the learned variance, the training schedule and the baselines, and the paragraph before it already names the earlier uses of temporal RBMs; this keeps the three contributions and the practical advantage and drops the repeats.

FIND:
```latex
Relative to earlier work on temporal RBMs, which generates, predicts or fills in motion-capture sequences, this paper makes three specific contributions. First, it turns the RTRBM into an unsupervised window encoder for biomechanical signals, with a learned per-feature variance and a training schedule that keeps it stable. Second, it provides an implementation in Learnergy and SIT-FUSE whose training gradients we verify against exact maximum likelihood (Appendix~\ref{app:verify}). Third, it measures what the recurrence and the learned variance each contribute, against PCA, autoencoder and summary-statistics baselines on simulated reaching and two gait cohorts. In practice, the encoder yields a compact 64-dimensional window embedding that a random-forest probe classifies more accurately than PCA and autoencoder embeddings on gait. This advantage depends on the learned variance more than on the recurrence, and per-channel summary statistics classify walking speed at least as well.
```

REPLACE WITH:
```latex
This paper makes three specific contributions relative to earlier work on temporal RBMs. It turns the RTRBM into an unsupervised window encoder for biomechanical signals, it provides an implementation in Learnergy and SIT-FUSE with training gradients verified against exact maximum likelihood (Appendix~\ref{app:verify}), and it measures what the recurrence and the learned variance each contribute. On gait, a random-forest probe classifies the resulting 64-dimensional embeddings more accurately than PCA and autoencoder embeddings. This advantage depends on the learned variance more than on the recurrence, and per-channel summary statistics do at least as well.
```

## 2. Section 2.8, Verification paragraph

Why: Three sentences about the gradient check merged into one.

FIND:
```latex
\paragraph{Verification.} We checked the training gradients against exact maximum likelihood on models small enough to enumerate (Appendix~\ref{app:verify}). For the Bernoulli model, the gradient of the training objective used by the code equals the gradient of the exact sequence log-likelihood to machine precision; for the learned-variance model, the two agree to within the sampling error of the negative phase (cosine similarity $1.00000$ for every parameter). Both gradients include the path through the recurrent chain. The conditionals implied by the joint energy equal those the classes sample from.
```

REPLACE WITH:
```latex
\paragraph{Verification.} We checked the training gradients against exact maximum likelihood on models small enough to enumerate (Appendix~\ref{app:verify}). Including the path through the recurrent chain, the code's gradient matches the exact log-likelihood gradient to machine precision for the Bernoulli model and within sampling error for the learned-variance model (cosine similarity $1.00000$). The conditionals implied by the joint energy equal those the classes sample from.
```

## 3. Section 3.9, Learned variance versus recurrence paragraph

Why: Drops 'for all 30 epochs' (stated in Appendix E), merges the two cohort sentences, and removes the repeat that the recurrence adds nothing under fixed variance.

FIND:
```latex
\paragraph{Learned variance versus recurrence.} To separate the two parts of the model, we retrained the canonical and $\mathbf{W}'=0$ models with $\boldsymbol{\sigma}$ fixed at 1 for all 30 epochs and everything else unchanged, on the reach data and in both gait cohorts (Appendix~\ref{app:variance}). With fixed variance, removing $\mathbf{W}'$ changes no probe in any dataset (Holm $p\ge0.11$). Learning the variance raises the random-forest accuracy of the recurrent model by $0.039$ in cohort~1 (95\% CI $[+0.018,+0.060]$, Holm $p=0.001$) and by $0.129$ in cohort~2 ($[+0.078,+0.185]$, Holm $p=0.002$). With fixed variance, the advantage over window PCA vanishes in cohort~1 ($+0.001$) and reverses in cohort~2 ($-0.095$, Holm $p=0.007$). The random-forest advantage on gait therefore depends largely on the learned variance, and under fixed variance the recurrence adds nothing detectable. The learned variance does not improve every probe; both fixed-variance models are better on reach joint speed ($+0.125$ and $+0.085$) and on the cohort-1 linear probe ($+0.037$ and $+0.050$; Holm $p\le0.03$ for all four). These runs keep the learning rates selected for the learned-variance models.
```

REPLACE WITH:
```latex
\paragraph{Learned variance versus recurrence.} To separate the two parts of the model, we retrained the canonical and $\mathbf{W}'=0$ models on all three datasets with $\boldsymbol{\sigma}$ fixed at 1 and everything else unchanged (Appendix~\ref{app:variance}). With fixed variance, removing $\mathbf{W}'$ changes no probe in any dataset (Holm $p\ge0.11$). Learning the variance raises the random-forest accuracy of the recurrent model by $0.039$ in cohort~1 (95\% CI $[+0.018,+0.060]$, Holm $p=0.001$) and by $0.129$ in cohort~2 ($[+0.078,+0.185]$, Holm $p=0.002$), and without it the advantage over window PCA vanishes in cohort~1 ($+0.001$) and reverses in cohort~2 ($-0.095$, Holm $p=0.007$). The random-forest advantage on gait therefore depends largely on the learned variance. Fixed variance does better on reach joint speed ($+0.125$ and $+0.085$ for the two models) and on the cohort-1 linear probe ($+0.037$ and $+0.050$; Holm $p\le0.03$ for all four). These runs reuse the learning rates of the learned-variance models.
```

## 4. Discussion, added sentence

Why: Same content, shorter.

FIND:
```latex
A fixed-variance control points to the learned variance as the main source of the gait advantage (\S\ref{sec:gait}).
```

REPLACE WITH:
```latex
The fixed-variance control points to the learned variance as the main source of the gait advantage (\S\ref{sec:gait}).
```

## 5. Appendix E, opening paragraph

Why: Drops the list of unchanged settings ("everything else" covers it) and shortens the seeding sentence.

FIND:
```latex
Table~\ref{tab:variance} crosses the two components of the model. The fixed-variance runs are the canonical and $\mathbf{W}'=0$ configurations with $\boldsymbol{\sigma}$ frozen at 1 for all 30 epochs; class, initialization, learning rate, schedule, data and splits are unchanged. With per-epoch seeding, a run with $\boldsymbol{\sigma}$ frozen for 30 epochs and a run with $\boldsymbol{\sigma}$ frozen for 15 epochs have identical training and validation errors for the first 15 epochs, so the two settings differ only in the updates of $\boldsymbol{\sigma}$. Contrasts use the subject- and episode-level inference of \S\ref{sec:inference}, with Holm correction over the probes of each dataset.
```

REPLACE WITH:
```latex
Table~\ref{tab:variance} crosses the two components of the model. The fixed-variance runs freeze $\boldsymbol{\sigma}$ at 1 for all 30 epochs and change nothing else. With per-epoch seeding, freezing $\boldsymbol{\sigma}$ for 30 or for 15 epochs gives identical training and validation errors over the first 15 epochs, so the two settings differ only in the updates of $\boldsymbol{\sigma}$. Contrasts use the inference of \S\ref{sec:inference}, with Holm correction over the probes of each dataset.
```

## 6. Table 11 caption

Why: Shorter caption with the same information.

FIND:
```latex
\caption{The four combinations of variance (learned, or fixed at $\sigma=1$) and recurrence ($\mathbf{W}'$ learning-rate multiplier $\times0.01$, or $\mathbf{W}'=0$), as means over the ten splits of each dataset. Reach columns give the test $R^2$ of the ridge probes and the median per-channel $R^2$ of the reconstruction; gait columns give walking-speed accuracy. The fixed-variance runs keep the learning rates selected for the learned-variance models, which favours the learned variance in reconstruction; with its own learning rate, the fixed-variance model of \S\ref{sec:modelcomp} reaches a median $R^2$ of 0.57.}
```

REPLACE WITH:
```latex
\caption{Learned or fixed ($\sigma=1$) variance crossed with recurrence ($\mathbf{W}'$ multiplier $\times0.01$) or none ($\mathbf{W}'=0$); means over the ten splits of each dataset. Reach columns give probe $R^2$ and the median per-channel reconstruction $R^2$; gait columns give walking-speed accuracy. The fixed-variance runs reuse the learning rates of the learned-variance models, which favours the learned variance in reconstruction (the fixed-variance model of \S\ref{sec:modelcomp}, with its own learning rate, reaches a median $R^2$ of 0.57).}
```

## 7. Appendix F, last paragraph

Why: Removes 'we compute'/'we estimate' repetition.

FIND:
```latex
Table~\ref{tab:verify} reports the checks. For the Bernoulli model, we compute the exact log-likelihood and the negative-phase expectation by enumerating all visible configurations. For the learned-variance model, we compute $Z$ in closed form by enumerating the hidden configurations and integrating over the Gaussian visible units, and we estimate the negative phase from $4\times10^5$ exact draws of $p(\mathbf{v}\mid\hat{\mathbf{h}}_{t-1})$. Exact CD-1 gradients differ from the maximum-likelihood gradient (cosine similarity 0.80 to 1.00 across the parameters of the learned-variance model), which is the expected bias of CD-1.
```

REPLACE WITH:
```latex
Table~\ref{tab:verify} reports the checks. For the Bernoulli model, we compute the exact log-likelihood and the negative-phase expectation by enumerating all visible configurations. For the learned-variance model, we obtain $Z$ in closed form by enumerating the hidden configurations and integrating over the Gaussian visible units, and estimate the negative phase from $4\times10^5$ exact draws of $p(\mathbf{v}\mid\hat{\mathbf{h}}_{t-1})$. Exact CD-1 gradients differ from the maximum-likelihood gradient (cosine similarity 0.80 to 1.00 across the parameters of the learned-variance model), as expected from the bias of CD-1.
```

## 8. Appendix G, configuration table

Why: Removes the Hardware row (Section 2.4 already says CPU).

FIND:
```latex
Hardware & CPU \\
```

REPLACE WITH:
```latex
(delete the line)
```
