# main.tex (v13) — exact find/replace list after the Gaussian-energy fix

Every `FIND` block below is a verbatim, unique substring of `main.tex` v13 (checked by script). Every number in a `REPLACE` block comes from `experiments/signfix_rerun/paper_numbers.json` (built by `collect_paper_numbers.py` from the raw result files). Line numbers are v13 line numbers (before any of your edits shift them, so work top to bottom or search by the FIND text).

Replace figures with the files in `outputs/new_figures_for_paper/` (same filenames the paper already uses): `fig1_training_mse_comparison.png`, `fig2_pca.png`, `fig3_cluster_examples.png`, `fig3_supplement_all10clusters.png`, `fig4_cluster_analysis.png`.

---

## 0. READ FIRST — what changed and what you must decide

**Why every number moved.** `RTVarianceGaussianRBM` (and the gated/CRBM variants built on it) had the quadratic term of its energy with the wrong sign (`energy = -v - h` instead of `v - h`). Maintainer review (learnergy PR #74 → #75) caught it. I verified by brute-force enumeration of all 2^n_h hidden configurations at toy size that the corrected energy equals the true Gaussian-Bernoulli free energy (error ~2e-7; the old code was off by up to 16.8). Fix is in the dev repo and the learnergy fork; regression tests are in `tests/test_gaussian_free_energy.py`.

**The sign fix alone is not enough, and this is a decision for you + Nick.** With only the sign fixed (mean-field negative particle, "variant A"), σ drifts upward (mean 1.34 vs 0.59 before) and training MSE gets worse (1219.7). The old buggy model "worked" by accident. The maintainer's rewrite (PR #75) also *samples* the negative particle from N(mean, σ²) instead of using the deterministic mean ("variant B"). Under B σ stays at 0.52–1.02 and training behaves. **All numbers below are variant B.** I added `negative_particle = "sample"` (default) / `"mean"` (legacy) to `RTVarianceGaussianRBM`; the gated, CRBM and full-CRBM subclasses inherit it. This conflicts with your standing rule of feeding mean-field activations through the Gibbs loop — that rule is still true for the *hidden* recurrence (and the paper's §2 text about mean-field $\hat h_{t-1}$ stays), but the *visible negative particle* is now sampled. **Tell Nick before sending the draft.** If he insists on mean-field, variant-A numbers are in §12 below and the paper text changes differently.

**Four conclusions of the paper flip or weaken. Check you are comfortable with each:**

1. **"Naive joint σ training diverges" is not reproduced.** Training σ from epoch 1 (no warmup) converges (final MSE 1145.6 vs 1160.5 with warmup; silhouette 0.329 vs 0.329; σ ends in [0.43, 1.02]). Contribution 1, §2.4 and the contribution summary must stop claiming warmup is necessary. (Single seed. The old divergence was presumably the buggy energy and/or the earlier MinMax scaling.)
2. **The "CRBM gives a ~20% silhouette improvement" claim is gone.** Under the corrected model CRBM test silhouette is 0.320 vs 0.326 canonical. Gated 0.336. All differences are far inside seed noise (see 3).
3. **Seed noise is bigger than most differences you report.** I reran the canonical config with seeds 1 and 2 (seed also changes the 70/15/15 episode split): final MSE 1160.5 / 1201.6 / 1174.2, trainval silhouette 0.329 / 0.367 / 0.363 (mean 0.353, SD 0.021; test silhouette 0.326 / 0.382 / 0.377). So the T / n_h ablation differences (≤ 0.04) and the memory-mechanism differences (≤ 0.015) are within seed variation. The T/n_h trends in the old text (monotone decline) are not present anymore.
4. **The full-CRBM "unstable / negative result" reverses.** With the corrected energy both CD-1 and PCD train stably (A-norm grows to ~2.0–2.4, σ stays 0.78–0.87, MSE ↓ monotonically) and reconstruct far better (median R² 0.48–0.53, zero negative channels, muscle-activation R² 0.31–0.34). **Caveat:** that is because the dynamic visible bias is a linear function of the five preceding raw frames, so it is an autoregressive predictor, not an encoder; the numbers are not comparable to the other models. Clustering did **not** improve (test silhouette 0.271 PCD / 0.179 CD-1). Also: this reverses your muscle-activation "i.i.d. noise" explanation (see §11).

**Not re-verified (cannot be done from my sandbox):** the IIC λ=1 (8/10) vs λ=3 (10/10) claim in the Discussion. The script that produced it was never saved and it depends on SIT-FUSE's IIC head trained on the *new* frozen encoder. See §10; the safe edit removes the counts.

**Also keep in mind:** fig 4 now shows k=10 sits at a local silhouette *dip* (0.329 vs 0.361 at k=9, 0.339 at k=11). Not wrong, but a reviewer will notice. Reworded in §8.

---

## 1. Abstract (line 32)

FIND
```text
testing alternative memory mechanisms against this baseline, a CRBM-style history-conditioned variant recovers a consistent ~20\% improvement in clustering separation.
```
REPLACE WITH
```text
testing two alternative memory mechanisms (gated recurrence and CRBM-style history conditioning) against this baseline lowers held-out reconstruction error by 3--5\% without a clustering improvement larger than seed-to-seed variation.
```
(held-out MSE: 1134.7 → 1103.3 gated = −2.8%; → 1079.1 CRBM = −4.9%. "3--5%" is rounded up from 2.8; if you want it exact write "about 3--5\%".)

## 2. Contribution 1 (line 126)

FIND
```text
show that a two-phase training schedule where we freeze the variance parameters before unfreezing them is what makes this extension trainable; naive joint training diverges, and fixed variance collapses to flat-line reconstructions on low-variance channels.
```
REPLACE WITH
```text
show that learning the variance avoids the flat-line reconstructions on low-variance channels that a fixed variance produces; we train it with a standard two-phase schedule (variance frozen, then unfrozen), although a control run with joint training from epoch 1 converged to a comparable solution, so on this data the warmup is a precaution rather than a requirement.
```

## 3. Contribution 6 (line 131)

FIND
```text
find that CRBM-style conditioning gives a consistent clustering improvement at a reconstruction cost, while gating gives a mixed result. We also report a negative result from attempting to restore the CRBM's full dynamic-visible-bias formulation.
```
REPLACE WITH
```text
find that both give modest reconstruction gains (3--5\% lower held-out MSE) without a clustering improvement larger than seed-to-seed variation. We also train the CRBM's full formulation with a dynamic visible bias; it is stable under both CD-1 and PCD and reconstructs much more accurately because it conditions on raw preceding frames, but it does not improve clustering.
```

## 4. "What is new" paragraph (line 134)

FIND
```text
a variance warmup-and-clamp training protocol that we found empirically necessary to avoid divergence on this data (Contribution 1)
```
REPLACE WITH
```text
a variance warmup-and-clamp training protocol, which we found to be a stability precaution rather than a requirement on this data (Contribution 1)
```

## 5. §2.4 Training RTVarianceGaussianRBM (lines 191, 193, 195, algorithm box)

### 5a (line 191, first sentence)

FIND
```text
Learning $\boldsymbol{\sigma}$ jointly with the other parameters from epoch 1 diverges. \citet{cho2011improved} show that the variance parameters and the weight matrix interactions amplify early instabilities, so we follow their two-phase schedule:
```
REPLACE WITH
```text
\citet{cho2011improved} show that the variance parameters and the weight matrix interactions can amplify early instabilities, so we follow their two-phase schedule:
```

### 5b (line 191, last sentence)

FIND
```text
We also clip gradients (max norm $= 1.0$), pass mean-field visible values through the Gibbs loop, and clamp $\sigma_i \in [0.1, 10.0]$ after every optimizer step, which keeps the negative phase from exploding.
```
REPLACE WITH
```text
We also clip gradients (max norm $= 1.0$), sample the visible negative particle from its Gaussian conditional, and clamp $\sigma_i \in [0.1, 10.0]$ after every optimizer step. In our runs the clamp never binds ($\sigma_i$ ends in $[0.52, 1.02]$), so it acts only as a safeguard. As a control, we also ran the schedule without warmup ($\boldsymbol{\sigma}$ trainable from epoch 1): it converged to a comparable solution (final MSE 1145.6 versus 1160.5; trainval silhouette 0.329 versus 0.329), so we retain the warmup for consistency with \citet{cho2011improved} rather than because training fails without it.
```

### 5c (line 193, seeds)

FIND
```text
we do not currently report variance across seeds.
```
REPLACE WITH
```text
we repeated the canonical configuration with two further seeds (which also change the episode split): final MSE was 1160.5, 1201.6, and 1174.2, and trainval silhouette 0.329, 0.367, and 0.363 (mean 0.353, SD 0.021) for seeds 42, 1, and 2, so silhouette differences below roughly 0.04 in the comparisons below should be read as within seed variation. All other results use seed 42 only.
```
(Your sentence before it says "All experiments use a single fixed random seed (42) ...; we do not currently report variance across seeds." After the replacement it reads "All experiments use a single fixed random seed (42) for data splitting, weight initialization, and $k$-means initialization; we repeated ... All other results use seed 42 only." — the "All experiments use a single fixed random seed" part is now slightly redundant; change "All experiments use" → "Experiments use" if you want it tighter. Optional.)

### 5d (line 195, negative phase wording)

FIND
```text
Within a single timestep's Gibbs step, the visible unit is sampled from its Gaussian conditional and replaced by its conditional mean; only the mean propagates forward (into the negative-phase energy term and the reconstruction-quality metric), and it is detached before the cost is formed, so gradients never flow back through the sampling step itself: the standard CD stop-gradient trick.
```
REPLACE WITH
```text
Within a single timestep's Gibbs step, the visible unit is sampled from its Gaussian conditional $\mathcal{N}(\mathbf{W}\mathbf{h}+\mathbf{a}, \boldsymbol{\sigma}^2)$; this sample is the negative particle, used both to compute the negative-phase hidden conditional and in the negative-phase energy term, and it is detached before the cost is formed, so gradients never flow back through the sampling step itself: the standard CD stop-gradient trick. The reconstruction-quality metric (MSE) is computed on the conditional mean $\mathbf{W}\mathbf{h}+\mathbf{a}$, not on the noisy sample.
```

### 5e Algorithm box (lines 205–208)

FIND
```text
    v_recon, v_recon_mean <- visible_sampling(neg_h)      // v_recon ~ N(Wh+a, sigma^2), discarded
    neg_probs, neg_h <- hidden_sampling(v_recon_mean, h_prev)
    v_recon_mean <- detach(v_recon_mean)                   // stop-gradient, standard CD estimator
    cost_t <- energy(v_t, h_prev) - energy(v_recon_mean, h_prev)
```
REPLACE WITH
```text
    v_neg, v_mean <- visible_sampling(neg_h)               // v_neg ~ N(Wh+a, sigma^2); v_mean = Wh+a
    neg_probs, neg_h <- hidden_sampling(v_neg, h_prev)
    v_neg <- detach(v_neg)                                 // stop-gradient, standard CD estimator
    cost_t <- energy(v_t, h_prev) - energy(v_neg, h_prev)  // energy = free energy of the Gaussian-Bernoulli RBM
    mse_t <- ||v_t - v_mean||^2 / batch                    // reported metric uses the mean reconstruction
```

## 6. §3.1 Model comparison (lines 318, 324)

FIND
```text
RTVarianceGaussianRBM fixes both problems, as MSE drops from 1519.23 to 1118.48 over 30 epochs.
```
REPLACE WITH
```text
RTVarianceGaussianRBM fixes both problems, as MSE drops from 1519.12 to 1159.89 over 30 epochs.
```

FIND
```text
joint kinematics (positions and velocities, 40 of 80 channels) reconstruct well (median per-channel $R^2$ of 0.77 and 0.58 respectively on held-out test data), while the 34 muscle-activation channels are reconstructed near chance (median $R^2 = 0.004$, with 12 channels below the predict-the-mean baseline).
```
REPLACE WITH
```text
joint kinematics (positions and velocities, 40 of 80 channels) reconstruct well to moderately well (median per-channel $R^2$ of 0.85 and 0.48 respectively on held-out test data), while the 34 muscle-activation channels are reconstructed near chance (median $R^2 = -0.006$, with 28 of the 34 channels below the predict-the-mean baseline).
```

Fig 1 caption (line 324):

FIND
```text
fixed-variance Gaussian (red) 1072.30, RTVarianceGaussianRBM (green) 1118.48.
```
REPLACE WITH
```text
fixed-variance Gaussian (red) 1072.08, RTVarianceGaussianRBM (green) 1159.89.
```
(Bernoulli 347.96 is unchanged. Note: the Fig. 1 run and the canonical pipeline run, both seed 42, end at 1159.89 vs 1160.50 because of data-order RNG; that is why §3.1 uses 1159.89 and §3.2 onward uses 1160.5. In the old paper both happened to be the same 1118.48. If you want one number everywhere, add the footnote "Fig. 1 and the canonical run differ by 0.05% in final MSE due to data-order randomness." — optional.)

## 7. §3.2–3.3 Embeddings, PCA, cluster description, test split

Line 330:

FIND
```text
(675 to 1{,}813 sequences each), with normalized entropy 0.976 and a silhouette score of 0.290.
```
REPLACE WITH
```text
(718 to 1{,}810 sequences each), with normalized entropy 0.983 and a silhouette score of 0.329.
```

Line 332:

FIND
```text
puts 56.3\% of the variance on the first principal component
```
REPLACE WITH
```text
puts 86.9\% of the variance on the first principal component (98.5\% cumulative with the second)
```

Line 338 (Fig 2 caption):

FIND
```text
PC1 accounts for 56.3\% of variance.
```
REPLACE WITH
```text
PC1 accounts for 86.9\% of variance.
```

Line 346 (three largest clusters; the previous "farthest and fastest" cluster is no longer among the three largest — it is now the 4th largest, n=1,282, reach error 0.535, trend −0.126):

FIND
```text
One cluster (n = 1{,}813) sits at moderate distance from the target and is steadily closing it (mean reach-error norm 0.449 m, falling by 0.094 m in the window versus a population mean of 0.372 m); a second (n = 1{,}710) is already near the target and largely static (mean reach-error norm 0.254 m, falling by only 0.021 m, and the lowest mean muscle-activation norm of the three at 1.467); and a third (n = 1{,}417) is the farthest from the target and closing fastest (mean reach-error norm 0.529 m, falling by 0.115 m, with the highest joint-speed and muscle-activation norms of the three).
```
REPLACE WITH
```text
One cluster (n = 1{,}810) sits at moderate distance from the target and is steadily closing it (mean reach-error norm 0.406 m, falling by 0.085 m in the window versus a population mean of 0.372 m); a second (n = 1{,}343) is already near the target and largely static (mean reach-error norm 0.279 m, falling by only 0.017 m, and the lowest mean muscle-activation norm of the three at 1.477); and a third (n = 1{,}298) is somewhat farther from the target and closing fastest of the three (mean reach-error norm 0.424 m, falling by 0.095 m, with the highest joint-speed and muscle-activation norms of the three at 0.073 and 1.558).
```

Line 350 (Fig 3 caption):

FIND
```text
cluster sizes 1{,}813, 1{,}710, and 1{,}417,
```
REPLACE WITH
```text
cluster sizes 1{,}810, 1{,}343, and 1{,}298,
```

Line 356 (test split):

FIND
```text
with reconstruction MSE at 1100.9 compared to 1118.48 on training; test reconstruction is actually about 1.6\% lower than training, which is consistent with no overfitting. All 10 clusters stay populated, the normalized entropy is 0.952, and silhouette score is 0.290 on training and validation.
```
REPLACE WITH
```text
with reconstruction MSE at 1134.7 compared to 1160.5 on training; test reconstruction is actually about 2.2\% lower than training, which is consistent with no overfitting. All 10 clusters stay populated, the normalized entropy is 0.938, and silhouette score is 0.326 on test versus 0.329 on training and validation.
```

## 8. §3.4 Ablation table + prose (lines 370–377, 379?, 383, 385) and §3.7 k-sweep (lines ~440–452)

Table rows. Replace each row (they are in two groups; the two $T=20,n_h=64$ rows are identical strings, so replace the whole 7-row block at once):

FIND
```text
$T=10$, $n_h=64$ & 565.8 & \textbf{0.309} & 0.993 \\
$T=20$, $n_h=64$ & 1118.48 & 0.289 & 0.977 \\
$T=30$, $n_h=64$ & 1689.2 & 0.271 & 0.977 \\
$T=40$, $n_h=64$ & 2290.9 & 0.279 & 0.971 \\
\midrule
$T=20$, $n_h=32$  & 1162.0 & \textbf{0.308} & 0.982 \\
$T=20$, $n_h=64$  & 1118.48 & 0.289 & 0.977 \\
$T=20$, $n_h=128$ & 1096.7 & 0.271 & 0.973 \\
```
REPLACE WITH
```text
$T=10$, $n_h=64$ & 582.3 & 0.354 & 0.981 \\
$T=20$, $n_h=64$ & 1160.5 & 0.329 & 0.983 \\
$T=30$, $n_h=64$ & 1745.0 & 0.370 & 0.956 \\
$T=40$, $n_h=64$ & 2344.4 & \textbf{0.371} & 0.954 \\
\midrule
$T=20$, $n_h=32$  & 1185.5 & 0.349 & 0.963 \\
$T=20$, $n_h=64$  & 1160.5 & 0.329 & 0.983 \\
$T=20$, $n_h=128$ & 1179.2 & \textbf{0.360} & 0.967 \\
```
(Sweep run gave 1160.44 for T=20/n_h=64; canonical run 1160.50; I use 1160.5 everywhere. Silhouette 0.3286 vs 0.3288, both 0.329.)

Line 383:

FIND
```text
Silhouette score is highest at the shortest window tested ($T = 10$: 0.309) and declines through $T = 30$ (0.271), ticking back up slightly at $T = 40$ (0.279). This is overall a mild decline, and none of these differences are large relative to a single run per configuration.
```
REPLACE WITH
```text
Silhouette score shows no systematic dependence on $T$ (0.354, 0.329, 0.370, and 0.371 for $T = 10, 20, 30, 40$); the $T = 20$ configuration used throughout the rest of the paper has the lowest silhouette of the four. All four values lie within about 0.04 of each other, which is comparable to the seed-to-seed spread of the canonical configuration (SD 0.021 across three seeds, \S2.4), so we do not claim a trend. Normalized entropy is lower at $T = 30$ and $T = 40$ (0.956 and 0.954) than at $T = 10$ and $T = 20$ (0.981 and 0.983).
```

Line 385:

FIND
```text
For hidden size, MSE stays nearly flat across configurations (1097--1162), and silhouette declines monotonically as $n_h$ grows, from 0.308 at $n_h = 32$ to 0.271 at $n_h = 128$ ($n_h = 64$ in between at 0.289). Entropy moves in the same direction as silhouette (0.982 down to 0.973), so there is no separation-versus-balance tension to report at this data scale. The values used throughout the rest of this paper, $T = 20$, $n_h = 64$, sit inside this gentle gradient.
```
REPLACE WITH
```text
For hidden size, MSE stays nearly flat across configurations (1161--1186), with $n_h = 64$ the lowest, and silhouette is non-monotonic in $n_h$ (0.349, 0.329, and 0.360 for $n_h = 32, 64, 128$), again within the seed-to-seed spread. Entropy ranges from 0.963 to 0.983, with $n_h = 64$ the most balanced. The values used throughout the rest of this paper, $T = 20$, $n_h = 64$, are therefore not selected on silhouette; they give the lowest reconstruction error among the hidden sizes tested.
```

### k-sweep paragraph (§3.7)

FIND
```text
Silhouette declines overall, from 0.421 at $k = 2$ down to 0.236 at $k = 20$, although not perfectly monotonically; small upticks appear at $k=8$, $k=12$, and $k=20$, on the order of the run-to-run noise expected from a single $k$-means fit per $k$.
```
REPLACE WITH
```text
Silhouette declines overall, from 0.619 at $k = 2$ down to 0.320 at $k = 20$, although not perfectly monotonically; small upticks appear at $k=7$, $k=11$, $k=13$, $k=16$, and $k=19$, on the order of the run-to-run noise expected from a single $k$-means fit per $k$. The value at $k = 10$ (0.329) sits at a local dip (0.361 at $k = 9$, 0.339 at $k = 11$), so $k = 10$ is not silhouette-optimal; we keep it as a fixed resolution for comparability.
```

FIND
```text
The within-cluster sum of squares decreases across the full range with no sharp elbow at any single $k$; $k = 10$ is not distinguished by an inertia elbow in this sweep,
```
REPLACE WITH
```text
The within-cluster sum of squares falls steeply up to about $k = 4$ and then decreases smoothly with no further elbow; $k = 10$ is not distinguished by an inertia elbow in this sweep,
```
(inertia: 16969, 11883, 9789, 7703, 6404 … 2125; max curvature at k=3.)

Fig 4 caption:

FIND
```text
Silhouette declines overall with minor non-monotonic upticks at $k=8,12,20$. Inertia decreases smoothly with no sharp elbow;
```
REPLACE WITH
```text
Silhouette declines overall with minor non-monotonic upticks at $k=7,11,13,16,19$. Inertia falls steeply to about $k=4$ and then decreases smoothly with no further elbow;
```

## 9. §3.5 W′=0 table and prose, §3.6 alternative-memory table and prose

Table rows (each FIND is unique):

FIND
```text
Final MSE & 1118.48 & 1118.51 \\
Trainval silhouette & 0.290 & 0.288 \\
Trainval entropy & 0.976 & 0.977 \\
Test silhouette & 0.290 & 0.291 \\
Test entropy & 0.952 & 0.954 \\
PC1 variance & 56.3\% & 57.2\% \\
```
REPLACE WITH
```text
Final MSE & 1160.50 & 1159.91 \\
Trainval silhouette & 0.329 & 0.329 \\
Trainval entropy & 0.983 & 0.985 \\
Test silhouette & 0.326 & 0.328 \\
Test entropy & 0.938 & 0.940 \\
PC1 variance & 86.9\% & 86.8\% \\
```

Prose (line 411), five separate edits:

FIND
```text
Each metric in Table~\ref{tab:wprime0} is statistically indistinguishable between the two models.
```
REPLACE WITH
```text
Every metric in Table~\ref{tab:wprime0} differs between the two models by less than 0.003 in silhouette and entropy and by 0.6 in MSE, well inside the seed-to-seed spread (\S2.4).
```

FIND
```text
$\|\mathbf{W}'\|_F = 0.70$ against $\|\mathbf{W}\|_F = 2.38$
```
REPLACE WITH
```text
$\|\mathbf{W}'\|_F = 0.72$ against $\|\mathbf{W}\|_F = 2.20$
```

FIND
```text
(mean $\ell_2$ difference of 0.024 across 64 dimensions in $[0,1]^{64}$)
```
REPLACE WITH
```text
(mean $\ell_2$ difference of 0.076 across 64 dimensions in $[0,1]^{64}$ when a window's preceding hidden state is swapped for that of a different window)
```
(The old 0.024 came from a scratch script that was never saved, so I recomputed it with this explicit definition — swapping $\hat h_{t-1}$ with another window's at the same timestep over all 11,220 windows. If you remember using a different definition, tell me and I'll recompute.)

FIND
```text
the Adjusted Rand Index is 0.977 and normalized mutual information is 0.970 between the recurrent and non-recurrent $k=10$ clusterings, which is close to the 0.994/0.990 ceiling
```
REPLACE WITH
```text
the Adjusted Rand Index is 0.952 and normalized mutual information is 0.951 between the recurrent and non-recurrent $k=10$ clusterings, which is close to the 0.997/0.995 ceiling
```
(Linear $R^2 = 0.9998$ is unchanged: recomputed 0.99980.)

FIND
```text
gives the same result (trainval silhouette 0.289 recurrent versus 0.291 non-recurrent)
```
REPLACE WITH
```text
gives the same qualitative result (trainval silhouette 0.321 recurrent versus 0.331 non-recurrent)
```

### Table `tab:altmemory` (lines ~422–433), now 5 columns

FIND
```text
Alternative memory mechanisms compared against the canonical/$\mathbf{W}'=0$ model of Table~\ref{tab:wprime0}.
```
REPLACE WITH
```text
Alternative memory mechanisms compared against the canonical and $\mathbf{W}'=0$ models of Table~\ref{tab:wprime0}.
```

FIND
```text
\begin{tabular}{lrrr}
\toprule
 & Canonical / $\mathbf{W}'=0$ & Gated & CRBM-style ($N=5$) \\
\midrule
Final MSE (train) & 1118.5 & 1098.0 & 1106.3 \\
Test MSE & 1100.9 & 1083.7 & 1116.0 \\
Median channel $R^2$ (test) & 0.042 & 0.065 & 0.030 \\
Trainval silhouette & 0.288 & 0.261 & \textbf{0.347} \\
Test silhouette & 0.291 & 0.285 & \textbf{0.341} \\
```
REPLACE WITH
```text
\begin{tabular}{lrrrr}
\toprule
 & Canonical & $\mathbf{W}'=0$ & Gated & CRBM-style ($N=5$) \\
\midrule
Final MSE (train) & 1160.5 & 1159.9 & 1117.7 & 1073.7 \\
Test MSE & 1134.7 & 1134.6 & 1103.3 & 1079.1 \\
Median channel $R^2$ (test) & 0.022 & 0.020 & 0.026 & 0.029 \\
Trainval silhouette & 0.329 & 0.329 & 0.341 & 0.314 \\
Test silhouette & 0.326 & 0.328 & 0.336 & 0.320 \\
```
(No bolding: no silhouette difference exceeds the 0.021 seed SD.)

Prose line 436:

FIND
```text
Gating produces a small reconstruction improvement (test MSE 1083.7 versus 1100.9) at a small cost to clustering separation (test silhouette 0.285 versus 0.291); this implies a roughly neutral result instead of an explicit win for either single metric. With CRBM-style history-conditioning, there is a different trade; we observe a consistent $\sim$20\% improvement in silhouette score (0.341 versus 0.291 on test) at the cost of weaker per-channel reconstruction (median $R^2$ 0.030 versus 0.042), which is concentrated almost entirely in the muscle-activation channels (\S4).
```
REPLACE WITH
```text
Gating produces a small reconstruction improvement (test MSE 1103.3 versus 1134.7, $-2.8\%$) with a slightly higher silhouette (test 0.336 versus 0.326). CRBM-style history-conditioning gives a somewhat larger reconstruction improvement (test MSE 1079.1, $-4.9\%$) with a slightly lower silhouette (test 0.320 versus 0.326); median per-channel $R^2$ moves from 0.022 to 0.026 and 0.029 respectively, so the muscle-activation gap (\S4) remains. All silhouette differences here are smaller than the seed-to-seed spread (SD 0.021, \S2.4), so we read both mechanisms as giving a modest reconstruction gain and no detectable clustering gain on this data.
```

Prose line 438 (full-CRBM paragraph; this is the reversal):

FIND
```text
Furthermore, we also attempted to restore the CRBM's full formulation by adding a symmetric dynamic \emph{visible} bias along with the hidden bias above; we trained this with both CD-1 and Persistent Contrastive Divergence \citep{tieleman2008training} to rule out CD-1's data-anchored negative phase as the cause. Neither training procedure was stable at this data's scale (80 visible units, window order 5). The dynamic visible bias's norm and the training MSE grew without bound within 10--20 epochs across the learning rates and weight-decay settings we tried.
```
REPLACE WITH
```text
Furthermore, we also trained the CRBM's full formulation, adding a symmetric dynamic \emph{visible} bias (a linear function of the same $N=5$ preceding frames) along with the hidden bias above, with both CD-1 and Persistent Contrastive Divergence \citep{tieleman2008training}. Both procedures train stably at this data's scale (80 visible units, window order 5, default learning rate): final training MSE is 501.6 (CD-1) and 536.9 (PCD), test MSE 605.9 and 641.3, and median per-channel $R^2$ 0.53 and 0.48 with no channel below the predict-the-mean baseline (muscle-activation channels: 0.34 and 0.31). These numbers are not comparable to those of the other models in Table~\ref{tab:altmemory}: the dynamic visible bias shifts each frame's reconstruction mean by a learned function of the five preceding raw frames, so this model reconstructs more like an autoregressive predictor than a bottlenecked encoder. Clustering did not improve: trainval silhouette was 0.153 (CD-1) and 0.330 (PCD), and test silhouette 0.179 and 0.271, versus 0.329 and 0.326 for the canonical model. We ran one seed per procedure.
```
(Never claim "unstable" for this model again; the earlier divergence came with the incorrect energy.)

## 10. Discussion (lines 454–466) and Conclusion (line 470)

Line 454:

FIND
```text
0.290 against 0.290 on training and validation, which is only a gap of 0.0005.
```
REPLACE WITH
```text
0.326 against 0.329 on training and validation, which is only a gap of 0.0024.
```

Line 456:

FIND
```text
(56.3\% of variance, 94.6\% cumulative with PC2)
```
REPLACE WITH
```text
(86.9\% of variance, 98.5\% cumulative with PC2)
```

Line 460:

FIND
```text
a gated RTRBM variant gives a small reconstruction gain at a small cost to clustering separation, a roughly neutral result, while a CRBM-style mechanism that conditions on a fixed window of past frames \citep{taylor2006modeling} rather than a recurrent state gives a clearer, one-directional improvement in cluster separation at some cost to reconstruction.
```
REPLACE WITH
```text
a gated RTRBM variant and a CRBM-style mechanism that conditions on a fixed window of past frames \citep{taylor2006modeling} rather than a recurrent state each give a small reconstruction gain (3--5\% lower held-out MSE) with no clustering change beyond seed-to-seed variation.
```

Line 462:

FIND
```text
The fact that $n_h = 64$ beats $n_h = 128$ at this data scale is a consequence of the same limitation: with a near-1D structure, 128 dimensions is much more room than needed, and the extra space fills with noise.
```
REPLACE WITH
```text
With a near-1D embedding structure, 64 dimensions is already more room than the task needs, which is consistent with $n_h = 64$ giving the lowest reconstruction MSE of the three sizes tested and with silhouette showing no systematic dependence on $n_h$ (\S3.4).
```

Line 464 (IIC; **not re-verifiable here**). Safest edit: drop the counts, keep the argument.

FIND
```text
Specifically, the IIC head activates only 8 of the 10 clusters at the default loss weighting ($\lambda = 1$), rising to 10 of 10 when the marginal-entropy term is weighted more heavily ($\lambda = 3$).
```
REPLACE WITH
```text
In our earlier experiments the IIC head's cluster usage was sensitive to the weighting of the marginal-entropy term ($\lambda$), with a higher weighting restoring use of all 10 clusters.
```
Also in the same paragraph:

FIND
```text
pre-training the encoder with Contrastive Divergence and then freezing it caused embeddings to collapse under the IIC head, but we cannot rule out sample count as the explanation instead of freezing.
```
REPLACE WITH
```text
pre-training the encoder with Contrastive Divergence and then freezing it led the IIC head to use fewer than all 10 clusters at the default weighting, but we cannot rule out sample count as the explanation instead of freezing.
```
**To keep the exact counts you would have to re-run the IIC head on the new frozen encoder in SIT-FUSE (`pretrain_rtdbn_dc.py`, λ=1 and λ=3, 100 episodes) — that run is on your GPU machine, not mine. Until then do not cite 8/10 and 10/10.** My earlier note (`notes/STANDARDSCALER_FIX_RESOLUTION.md`) already says that earlier numbers came from a simplified scratch script, not the real pipeline.

Line 466 (muscle activations; the full-CRBM result contradicts "close to i.i.d. noise"):

FIND
```text
is plausibly a consequence of the data-generating process rather than a limitation of the model architecture:
```
REPLACE WITH
```text
is plausibly a consequence of the data-generating process together with the per-frame bottleneck of the encoder:
```

FIND
```text
A channel whose value is close to i.i.d. noise conditioned on the recent window is not reconstructable by any encoder, regardless of capacity. This is testable: a task-directed or trained controller, where muscle activation is itself a smooth function of the movement plan, would be expected to close this gap substantially, and we would want to see that before concluding the encoder itself is at fault.
```
REPLACE WITH
```text
A channel driven by per-step random noise is only partly reconstructable from a bottlenecked per-frame code, but it is not entirely unpredictable: the CRBM variant with dynamic visible and hidden biases (\S3.6), which sees the five preceding raw frames, reaches a median $R^2$ of 0.31--0.34 on these channels versus $-0.006$ for the canonical encoder, so a substantial part of the activation signal is recoverable from recent history, plausibly because the momentum-biased policy makes consecutive actions correlated. A task-directed or trained controller, where muscle activation is itself a smooth function of the movement plan, would be expected to close the remaining gap, and we would want to see that before concluding the encoder itself is at fault.
```

Conclusion (line 470):

FIND
```text
Test-split silhouette score matches training silhouette to within 0.0005,
```
REPLACE WITH
```text
Test-split silhouette score matches training silhouette to within 0.003,
```

FIND
```text
testing gated and CRBM-style alternatives to plain recurrence (\S3.6) gives mixed and clearly positive results respectively, and enhances a concrete prediction for where recurrence should matter more: partially-observed, real-sensor data.
```
REPLACE WITH
```text
testing gated and CRBM-style alternatives to plain recurrence (\S3.6) gives modest reconstruction gains without a clustering gain beyond seed variation, which leaves open where memory should matter more: partially-observed, real-sensor data.
```

Also in the Conclusion, the sentence "the muscle-activation channels remain a weak point (\S4)" is still true. No change.

## 11. Appendix table (all 10 clusters)

Replace the ten data rows (cluster ids and sizes changed; ids are k-means labels and not comparable with the old ones):

FIND
```text
0 & 746  & 0.349 & $-$0.050 & 0.070 & 1.527 & 0.152 \\
1 & 1{,}813 & 0.449 & $-$0.094 & 0.070 & 1.534 & 0.170 \\
2 & 904  & 0.286 & $+$0.002 & 0.070 & 1.513 & 0.167 \\
3 & 882  & 0.418 & $-$0.130 & 0.081 & 1.560 & 0.269 \\
4 & 675  & 0.278 & $-$0.018 & 0.066 & 1.512 & 0.150 \\
5 & 932  & 0.220 & $-$0.032 & 0.065 & 1.525 & 0.121 \\
6 & 1{,}710 & 0.254 & $-$0.021 & 0.065 & 1.467 & 0.146 \\
7 & 1{,}204 & 0.501 & $-$0.107 & 0.075 & 1.559 & 0.201 \\
8 & 1{,}417 & 0.529 & $-$0.115 & 0.078 & 1.535 & 0.208 \\
9 & 937  & 0.318 & $-$0.057 & 0.081 & 1.593 & 0.303 \\
```
REPLACE WITH
```text
0 & 718  & 0.415 & $-$0.123 & 0.080 & 1.559 & 0.258 \\
1 & 1{,}298 & 0.424 & $-$0.095 & 0.073 & 1.558 & 0.184 \\
2 & 1{,}343 & 0.279 & $-$0.017 & 0.067 & 1.477 & 0.157 \\
3 & 1{,}282 & 0.535 & $-$0.126 & 0.081 & 1.528 & 0.224 \\
4 & 766  & 0.356 & $-$0.091 & 0.081 & 1.580 & 0.284 \\
5 & 997  & 0.329 & $-$0.016 & 0.075 & 1.573 & 0.235 \\
6 & 1{,}112 & 0.270 & $-$0.018 & 0.066 & 1.476 & 0.139 \\
7 & 1{,}110 & 0.338 & $-$0.051 & 0.069 & 1.538 & 0.146 \\
8 & 1{,}810 & 0.406 & $-$0.085 & 0.068 & 1.526 & 0.163 \\
9 & 784  & 0.330 & $-$0.038 & 0.066 & 1.512 & 0.138 \\
```
The sentence above it ("All 10 clusters show the same reach-progress organization", line 348) still holds: all ten trends are negative (−0.016 to −0.126) and larger mean reach error goes with faster closing.

---

## 12. If Nick insists on the mean-field (variant A) negative particle

Not the recommended path (σ drifts to 1.03–1.45, MSE worse), but for the record these are the variant-A (sign fix only) numbers, seed 42: canonical final MSE 1219.68, test MSE 1191.83, trainval/test silhouette 0.362/0.374, entropy 0.970/0.908, PC1 93.1%, median R² 0.018 (33 negative channels; qpos 0.848, qvel 0.229, act −0.005); W′=0 1221.83, silhouette 0.357/0.367; gated 1138.55, 0.282/0.290; CRBM 1065.93, 0.277/0.291. The qualitative conclusions (no recurrence benefit; CRBM does not help clustering) are the same under A and B; the numbers above would all need replacing. Files: `experiments/signfix_rerun/dev_repo_100/`, `ablation_wprime0/`, `ablation_gated/`, `ablation_crbm/`.

## 13. Things I did NOT change and you should double-check yourself

- The reproduction harness (`canonical_pipeline.py`) with the *buggy* energy reproduces your old numbers within RNG-ordering noise (1118.80 vs 1118.48; silhouette 0.292 vs 0.290; test MSE 1101.0 vs 1100.9), so the old and new results are comparable.
- The 1000-episode / PLOS-track results and the IMU real-data results were not rerun here. They share the buggy energy, so they must be regenerated before any use.
- Bernoulli (347.96) and fixed-variance Gaussian (1072.08, was 1072.30) models are unaffected by the bug; the tiny difference is RNG noise.
- Learnergy fork: sign fix and std fix are in; the `negative_particle` flag is only in the dev repo (`sit_fuse_rtrbm`). Port it before the next upstream push if Nick wants it.

## 14. Reproduction pointers

All raw outputs: `experiments/signfix_rerun/` (variant B = directories ending `_B`; `paper_numbers.json` is the single source). Scripts: `canonical_pipeline.py`, `ablation_wprime_zero.py`, `ablation_gated.py`, `ablation_crbm.py`, `crbm_full_retest.py` (`MODE=pcd|cd1`), `ablation_rtdbn_checkpointed.py` (`CFG_SUBSET`), `gen_fig1_B.py`, `gen_fig{2,3,4}*_B.py`, `gen_supplement_all_clusters_B.py`, `gen_normalized_mse_B.py`, `wprime_diagnostics_B.py`, `ablation_wprime_lastreadout_B.py`, `naive_joint_B.py`. Env flags: `NEGP=sample|mean`, `OUTSUF`, `SEED`, `TIME_BUDGET_S`.
