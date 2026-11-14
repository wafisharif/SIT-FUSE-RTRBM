# main.tex v13 -> v14 update list, FINAL (round 1 + round 2; supersedes the earlier 39-pair version and MAIN_TEX_V13_FIX_LIST.md)

Every FIND is a verbatim, unique substring of v13 `main.tex` (checked by script: 40 pairs, 0 non-unique/missing, strictly in document order). Apply in the order below, top to bottom (each FIND is unaffected by earlier REPLACEs). All 40 pairs were applied to a copy of v13: it compiles (21 pages, no undefined references). Numbers in REPLACE blocks were computed from result files by `experiments/signfix_rerun/build_round2.py` (asserting run counts) and cross-checked against `notes/RESULTS_*.txt`. Tests: dev repo 108 passed, fork temporal 69 passed. Paper edits are yours; I changed nothing in main.tex and committed nothing.

## READ FIRST

### Decisions for you / Nick (not mine to make)
1. **Sampled negative particle.** All final results use variant B (visible negative particle sampled from N(mean, sigma^2)). Ablation (canon, 5 seeds): sampled 533+-26 MSE, sigma 0.58, R^2 0.61 vs mean-field 1397+-24, sigma 6.65, R^2 -0.21 (sigma is driven to the clamp). This conflicts with the mean-field rule for the visible particle (hidden recurrence stays mean-field). Tell Nick before sending. The fork still defaults to mean-field; the dev repo has the flag `negative_particle="sample"|"mean"`. Sec 3.12 reports the ablation.
2. **How to word the positive-control result (Sec 3.9).** Pre-registered H1 (canon beats W'=0 on direction probe by >=0.05) was NOT supported at the validation-selected lr (0.484 vs 0.501). The lr-sensitivity arm (W' trained at the lr of W, lr 0.3: direction accuracy 1.000, 5 seeds) is exploratory and post-hoc, and I added the canon_wp1 arm after seeing the canon result (disclosed in the preregistration, Addendum A). The text therefore says the null is about reconstruction-selected training, not that the architecture cannot encode order. Confirm the wording with Nick.
3. **Non-RBM baselines weaken any family-level claim.** PCA and autoencoders reconstruct held-out windows almost perfectly (R^2 >= 0.998) vs RBMs about 0.5-0.64. The paper now says the RBMs are not competitive reconstructors; their only advantage is the speed probe (and silhouette), and the cause is untested (w0 also has it, so it is not recurrence). Decide whether you are comfortable with this framing.
4. **Learning-rate protocol.** Per-model lr chosen by validation reconstruction MSE only (single seed 42, different split); never tuned toward a downstream result. HP robustness on 3 fresh seeds picked canon lr 1 each time.
5. **Unverified / not done:** IIC lambda cluster counts (needs SIT_FUSE, text now says unverified); free-energy anomaly flagging and sample() quality not evaluated; IMU and 1000-episode results are not in the TMLR v13 text (PLOS only) so were not rerun.

### Honest summary of results
- Real reach data (10 seeds): no positive memory result. Recurrence null (canon vs W'=0 test MSE ~539 vs 538); gated gain is capacity (gnomem ~ gated); CRBM worse; masking velocity did not rescue memory. Silhouette anticorrelated with R^2 (Spearman -0.49 over n=100 in the new table; the old -0.58 was over 98 runs; check the replaced text for which applies).
- Synthetic positive control (noise 0.2, 10 seeds, lr 0.01): direction accuracy w0 0.501, canon 0.484, canon_wp1 0.508, crbm 0.498; H1 not supported (canon - w0 = -0.017, 95% CI [-0.039, +0.005]). Validity gates passed (order-free models 0.52-0.54; supervised GRU 1.000; seq2seq LSTM-AE 1.000). One-step skill: w0 0.000, canon 0.008, canon_wp1 0.250, crbm 0.893 (AR5 0.958, GRU 0.960). Noise 0.5 (5 seeds): no direction encoding at lr 0.01.
- Exploratory lr sensitivity (5 seeds): canon_wp1 direction acc 0.741 at lr 0.1 and 1.000 at lr 0.3 vs w0 0.48; val MSE about 21% higher at 0.3.
- Real data one-step prediction (5 fresh reruns): w0 -0.072, canon -0.057, canon_wp1 0.140, crbm 0.081; persistence 0.611, AR5 0.700, GRU 0.659. RTRBM is not useful as a forecaster here.
- ARI control (5 seeds): canon vs rerun 0.67, w0 vs rerun 0.66, canon vs w0 0.64: the canon/w0 difference is no larger than rerun variation.
- Defensible positives: learned variance beats fixed variance / Bernoulli; warmup helps; clusters transfer to held-out episodes; more hidden units reconstruct better; rigorous multi-seed protocol with preregistered controls.

### Retractions embedded in the replacements
"naive joint training diverges"; "~20% CRBM silhouette gain"; full-CRBM negative result; "muscle activation near chance / iid-noise explanation"; "n_h=64 beats 128"; Newtonian-completeness explanation as an established cause (now a hypothesis that was tested and not supported); IIC 8/10 vs 10/10 counts; 0.0005 train/test silhouette gap; PC1 56%.

### Caveats to keep in mind
E1b (lr sensitivity) is exploratory and post-hoc; noise 0.5 and E2 use 5 seeds not 10 (disclosed reduction, preregistration Addendum B); W' diagnostics on 3 seeds; hyperparameter search single seed; resumed runs not bit-reproducible; MSEs not comparable across scalings; the synthetic task is simple (a rotating point, direction +-1), so a positive result there would not imply real-world benefit; baselines are reconstruction/prediction only (no anomaly evaluation).

### Figure mapping (copy from `experiments/signfix_rerun/final_figures/`, also in outputs/new_figures_final/)
- fig1_training_curves.png -> fig1_training_mse_comparison.png
- fig2_pca.png -> fig2_pca.png
- fig3_examples.png -> fig3_cluster_examples.png
- supp_all_clusters.png -> fig3_supplement_all10clusters.png
- fig4_ksweep.png -> fig4_cluster_analysis.png (red line marks k=10)
No new figures are needed for the round-2 sections (tables only).

### Git (run yourself; I did not commit anything)
Dev repo (`C:\Users\wafis\Documents\SIT-FUSE-RTRBM`) -- many unrelated files already show as modified; stage only these:
```
git add src/sit_fuse_rtrbm/temporal/
git add tests/
git add experiments/signfix_rerun notes/RESULTS_*.txt notes/PREREGISTRATION_partial_observability.md notes/PREREGISTRATION_round2.md notes/MAIN_TEX_V14_UPDATE_LIST.md notes/v14_pairs_round1.json notes/v14_pairs_final.json notes/ref
git status --short   # review before committing (model checkpoints *.pt are gitignored)
git commit -m "Fix Gaussian free-energy sign; add sampled negative particle, grad clipping, multi-seed rerun, synthetic positive control, non-RBM baselines, prediction and robustness controls"
```
Fork (`C:\Users\wafis\Documents\learnergy`):
```
git add learnergy/models/temporal/rt_variance_gaussian_rbm.py learnergy/models/temporal/rt_gated_variance_gaussian_rbm.py tests/learnergy/models/temporal/test_rt_gated_variance_gaussian_rbm.py
git commit -m "Fix Gaussian free-energy sign/std; add memory flag and data-conditioned gates to gated model"
```
(The fork's sandbox showed a stale `.git/index.lock` I could not remove; if git complains, delete it manually.)

---

## 1. Abstract (line 32): the last three sentences

_Note: All numbers come from notes/RESULTS_seeds_final.txt. The 'classical control theory' sentence is removed because the masked-velocity experiment did not confirm that explanation (Sec 3.7 below)._

**FIND:**

`````latex
An ablation study characterizes how window length and embedding dimensionality affect this structure. A direct test of the recurrent connection shows it measurably changes the learned representation without improving downstream clustering under this task's fully-observed dynamics, a result we connect to classical control theory; testing alternative memory mechanisms against this baseline, a CRBM-style history-conditioned variant recovers a consistent ~20\% improvement in clustering separation.
`````

**REPLACE:**

`````latex
A ten-seed ablation shows that reconstruction quality depends on hidden size but not on window length. A direct test of the recurrent connection finds that it improves neither reconstruction nor any downstream probe on the reach data, and this null persists when joint velocities are removed from the model's input. A synthetic control in which the label can be read only from frame order shows that the recurrent connection can carry order into the embedding, but only when it is trained at a learning rate that reconstruction error would not select. Plain PCA and autoencoders reconstruct the reach windows far better than any RTRBM variant (median $R^2$ above 1.00 against at most 0.64), and silhouette score is anticorrelated with reconstruction quality, so it should not be used alone to compare models.
`````

## 2. Introduction, 4th paragraph: divergence claim

_Note: Joint training from epoch 1 did not diverge under the final protocol (5 seeds); it was worse (Sec 2.4)._

**FIND:**

`````latex
Extending it to Gaussian visible units with learned per-feature variance needs a specific training schedule to avoid divergence \citep{cho2011improved}.
`````

**REPLACE:**

`````latex
Extending it to Gaussian visible units with learned per-feature variance requires care in how the variance is trained \citep{cho2011improved}.
`````

## 3. Contribution 1 (line 126)

_Note: 539.5 vs 728.4 = -26%; R2 0.608 vs 0.568; bern 0.092; nowarm 716.0 vs 533.5 = warmup lowers by 25.5%._

**FIND:**

`````latex
show that a two-phase training schedule where we freeze the variance parameters before unfreezing them is what makes this extension trainable; naive joint training diverges, and fixed variance collapses to flat-line reconstructions on low-variance channels.
`````

**REPLACE:**

`````latex
show that learning the variance matters: over ten seeds, a learned per-feature variance lowers held-out reconstruction error by 26\% and raises median per-channel $R^2$ from 0.57 to 0.61 relative to a fixed unit variance (and a Bernoulli RTRBM reaches a median $R^2$ of only 0.09), and a two-phase schedule that freezes the variance for 15 epochs before unfreezing it lowers held-out error by a further 25\% relative to learning it from the first epoch (five seeds).
`````

## 4. Contribution 5 (line 130)

**FIND:**

`````latex
We directly test whether the recurrent connection is functionally necessary via a controlled $\mathbf{W}'=0$ ablation, and find that although it demonstrably changes the per-timestep representation, this does not translate into improved clustering under this task's fully-observed dynamics.
`````

**REPLACE:**

`````latex
We directly test whether the recurrent connection is functionally necessary via a controlled $\mathbf{W}'=0$ ablation over ten seeds, and find no benefit for reconstruction or for any downstream probe on the reach data, also when joint velocities are removed from the input. A pre-registered synthetic control in which the label depends on frame order shows that the null reflects reconstruction-selected training and not an inability of the architecture: with $\mathbf{W}'$ trained at a larger learning rate the recurrent connection encodes the rotation direction (accuracy 1.00 against 0.47 without it, five seeds), at the price of higher reconstruction error.
`````

## 5. Contribution 6 (line 131)

_Note: (539.5-467.7)/539.5=13.3%. fullc diverged seeds 1 (epoch 15) and 4 (epoch 20); lr 1.0: 10/10 diverged._

**FIND:**

`````latex
We test two alternative memory mechanisms: an LSTM-style gated recurrence and a CRBM-style history-conditioned hidden bias. We compare these against the $\mathbf{W}'=0$ baseline and find that CRBM-style conditioning gives a consistent clustering improvement at a reconstruction cost, while gating gives a mixed result. We also report a negative result from attempting to restore the CRBM's full dynamic-visible-bias formulation.
`````

**REPLACE:**

`````latex
We test two alternative memory mechanisms: an LSTM-style gated recurrence and a CRBM-style history-conditioned hidden bias. Against a matched control that keeps the gates but removes all memory, the gated model shows no benefit, so its 13\% lower held-out error reflects extra per-frame capacity rather than memory; CRBM-style conditioning reconstructs worse than the $\mathbf{W}'=0$ baseline. A CRBM variant that adds the dynamic visible bias trains only at small learning rates and diverged in 2 of 10 seeds even there. Non-RBM baselines (PCA and recurrent autoencoders) on identical splits reconstruct the reach windows far better (median $R^2$ above 1.00 against at most 0.64), so we do not claim that the RTRBM family is a better representation learner than simple baselines.
`````

## 6. Contribution paragraph after the list: warmup 'necessary'

**FIND:**

`````latex
a variance warmup-and-clamp training protocol that we found empirically necessary to avoid divergence on this data (Contribution 1)
`````

**REPLACE:**

`````latex
a variance warmup-and-clamp training protocol whose benefit we measure (Contribution 1)
`````

## 7. Sec 2.3: fixed-variance claim

_Note: gfix act R2 0.182+-0.010; canon 0.558+-0.008._

**FIND:**

`````latex
Setting $\sigma_i = 1$ for every $i$ breaks down on biomechanical data: features with a small natural range get mapped to near-zero after per-batch normalization, and the model settles on predicting the normalization mean instead of tracking the signal. In practice, this shows up as flat-line reconstruction on low-variance channels no matter how long training runs. Making $\boldsymbol{\sigma}$ a learnable per-feature parameter fixes this; each channel's output scale adapts to its own variance.
`````

**REPLACE:**

`````latex
Fixing $\sigma_i = 1$ for every $i$ gives a weaker model on these data: with globally standardized inputs (and per-batch normalization disabled), it reconstructs the 34 muscle-activation channels much less well than a learned $\boldsymbol{\sigma}$ does (median held-out $R^2$ 0.18 versus 0.56; \S3.1). Making $\boldsymbol{\sigma}$ a learnable per-feature parameter lets each channel's output scale adapt to its own variance.
`````

## 8. Sec 2.4, first paragraph (training schedule)

_Note: Sampled negative particle conflicts with Wafi's standing mean-field rule for the visible particle: TELL NICK. nowarm numbers from notes/RESULTS_warmup_control.txt (r2_neg 9,13,13,11,10)._

**FIND:**

`````latex
Learning $\boldsymbol{\sigma}$ jointly with the other parameters from epoch 1 diverges. \citet{cho2011improved} show that the variance parameters and the weight matrix interactions amplify early instabilities, so we follow their two-phase schedule: freeze $\boldsymbol{\sigma}$ for 15 epochs while $\mathbf{W}$, $\mathbf{W}'$, $\mathbf{a}$, $\mathbf{b}$, and $\mathbf{h}_0$ stabilize, then unfreeze it for 15 more. We also clip gradients (max norm $= 1.0$), pass mean-field visible values through the Gibbs loop, and clamp $\sigma_i \in [0.1, 10.0]$ after every optimizer step, which keeps the negative phase from exploding.
`````

**REPLACE:**

`````latex
We follow the two-phase schedule of \citet{cho2011improved}: $\boldsymbol{\sigma}$ is frozen at 1 for 15 epochs while $\mathbf{W}$, $\mathbf{W}'$, $\mathbf{a}$, $\mathbf{b}$, and $\mathbf{h}_0$ stabilize, then unfrozen for 15 more. Learning $\boldsymbol{\sigma}$ from epoch 1 does not diverge in our setting, but it is measurably worse: over five seeds held-out MSE is $716 \pm 36$ without the warmup versus $533 \pm 26$ with it, and 9--13 of 80 channels have negative held-out $R^2$ (versus about 2 with the warmup). We also clip gradients (global max norm $1.0$), draw the CD negative particle from the visible conditional $\mathcal{N}(\text{mean}, \boldsymbol{\sigma}^2)$ rather than using its mean, and clamp $\sigma_i \in [0.1, 10.0]$ after every optimizer step. Using the mean as the negative particle lets $\boldsymbol{\sigma}$ drift upward because the negative phase then has no noise term (in a single-seed check under the earlier learning-rate-0.001 protocol, mean $\sigma$ was 1.34 versus 0.59; we did not repeat this under the final protocol); sampling the negative particle matches the correction adopted in the upstream Learnergy implementation.
`````

## 9. Sec 2.4, second paragraph (hyperparameters, seeds)

_Note: Legacy lr=0.001 (5 seeds): test MSE 1180.4+-63.9. Selected lrs from experiments/signfix_rerun/probe/*._

**FIND:**

`````latex
$\boldsymbol{\sigma}$ is optimized directly as a standard deviation (not a log-variance reparameterization) and clamped to $[0.1, 10.0]$ after every optimizer step. $\mathbf{W}$ and $\mathbf{W}'$ are initialized from $\mathcal{N}(0, 0.01^2)$; all bias vectors ($\mathbf{a}$, $\mathbf{b}$, $\mathbf{h}_0$) are initialized to zero; $\boldsymbol{\sigma}$ is initialized to $\mathbf{1}$. We use plain SGD (no momentum, no weight decay, no learning-rate schedule) at a fixed learning rate of $0.001$, batch size 32, gradient norm clipped to $1.0$, on CPU. All experiments use a single fixed random seed (42) for data splitting, weight initialization, and $k$-means initialization; we do not currently report variance across seeds.
`````

**REPLACE:**

`````latex
$\boldsymbol{\sigma}$ is optimized directly as a standard deviation (not a log-variance reparameterization) and clamped to $[0.1, 10.0]$ after every optimizer step. $\mathbf{W}$ and $\mathbf{W}'$ are initialized from $\mathcal{N}(0, 0.01^2)$; all bias vectors ($\mathbf{a}$, $\mathbf{b}$, $\mathbf{h}_0$) are initialized to zero; $\boldsymbol{\sigma}$ is initialized to $\mathbf{1}$. We use plain SGD (no momentum, no weight decay, no learning-rate schedule), batch size 32, on CPU. The raw gradient norm is of order $10^2$ early in training (we observed 400--500 in a diagnostic run), so clipping to norm $1.0$ makes each update a step of length equal to the learning rate. At the learning rate of $0.001$ used in earlier versions of this work the models were severely under-trained (held-out MSE $1180 \pm 64$ versus $539 \pm 27$ at the rate below; five seeds). We therefore selected each model's learning rate by a grid search on validation reconstruction MSE only (one seed; clustering and probe outcomes were never used for selection): 1.0 for the canonical, $\mathbf{W}'=0$ and gated models (with a $0.01\times$ multiplier on the learning rate of the group containing $\mathbf{W}'$ and $\mathbf{h}_0$ for the canonical model), 0.3 for the CRBM-style model, 0.01 for the full CRBM, 0.3 for the fixed-variance Gaussian model, and 0.1 for the Bernoulli model. Unless stated otherwise every result below is over ten seeds (1--10); the seed controls the 70/15/15 episode split, weight initialization, and $k$-means initialization, and models are compared paired by seed (same split). We report mean $\pm$ SD, paired differences with 95\% bootstrap confidence intervals, paired $t$ and Wilcoxon tests, and Holm correction over the full family of comparisons in the released analysis script.
`````

## 10. Sec 2.4, third paragraph (Gibbs step description)

**FIND:**

`````latex
Within a single timestep's Gibbs step, the visible unit is sampled from its Gaussian conditional and replaced by its conditional mean; only the mean propagates forward (into the negative-phase energy term and the reconstruction-quality metric), and it is detached before the cost is formed, so gradients never flow back through the sampling step itself: the standard CD stop-gradient trick.
`````

**REPLACE:**

`````latex
Within a single timestep's Gibbs step, the visible unit is sampled from its Gaussian conditional; this sample (detached, so that gradients never flow back through the sampling step itself: the standard CD stop-gradient trick) is the negative particle in the energy term, while the reconstruction-quality metric uses the conditional mean.
`````

## 11. Sec 2.4 algorithm box: negative phase lines

**FIND:**

`````latex
    v_recon, v_recon_mean <- visible_sampling(neg_h)      // v_recon ~ N(Wh+a, sigma^2), discarded
    neg_probs, neg_h <- hidden_sampling(v_recon_mean, h_prev)
    v_recon_mean <- detach(v_recon_mean)                   // stop-gradient, standard CD estimator
    cost_t <- energy(v_t, h_prev) - energy(v_recon_mean, h_prev)
`````

**REPLACE:**

`````latex
    v_recon, v_recon_mean <- visible_sampling(neg_h)   // v_recon ~ N(Wh+a, sigma^2)
    neg_probs, neg_h <- hidden_sampling(v_recon, h_prev)
    v_recon <- detach(v_recon)                             // stop-gradient, standard CD estimator
    cost_t <- energy(v_t, h_prev) - energy(v_recon, h_prev)  // energy = free energy F(v)
    // (the reported reconstruction MSE uses v_recon_mean)
`````

## 12. Sec 2.7 (end of Clustering): add evaluation protocol

_Note: Probe definitions from seed_run.py (tg())._

**FIND:**

`````latex
$H_{\text{norm}} = 1$ is uniform cluster sizes; $H_{\text{norm}} = 0$ is complete collapse.
`````

**REPLACE:**

`````latex
$H_{\text{norm}} = 1$ is uniform cluster sizes; $H_{\text{norm}} = 0$ is complete collapse.

Because silhouette depends on embedding geometry rather than on how much of the input an embedding retains, we also report (i) held-out per-channel $R^2 = 1 - \text{MSE}_c/\text{Var}_c$ of the mean reconstruction (reconstruction from sampled hidden states), summarized by its median over channels and by channel group (positions 0--19, velocities 20--39, tip position 40--42, reach error 43--45, muscle activations 46--79), and (ii) ridge-regression probes (penalty 1.0) fit on the train+validation embeddings and scored by $R^2$ on the test embeddings, for the following targets: window-mean reach error, the change in reach error over the window (reach trend), mean joint speed, the change in joint velocity between the first and last five frames, the signed mean joint velocity, the final-frame joint-velocity vector, and the relative position of the window within its episode (phase). We also report normalized mutual information (NMI) between the $k$-means clusters and ten equal phase bins.
`````

## 13. Sec 3.1: opening paragraphs (replaces both paragraphs before Figure 1)

_Note: canon qpos .858 qvel .764 act .558; gfix qpos .929 act .182; r2_neg canon 1.8; bern 28.2. CI for r2_median canon-gfix [+0.0248,+0.0562]; test_mse [-199.1,-177.3]._

**FIND:**

`````latex
We run three RTRBM variants at $n_v = 80$, $n_h = 64$, CD-1, $T = 20$, for 30 epochs, changing the visible unit parameterization.

RTVarianceGaussianRBM fixes both problems, as MSE drops from 1519.23 to 1118.48 over 30 epochs. Reconstruction quality is not uniform across channels: joint kinematics (positions and velocities, 40 of 80 channels) reconstruct well (median per-channel $R^2$ of 0.77 and 0.58 respectively on held-out test data), while the 34 muscle-activation channels are reconstructed near chance (median $R^2 = 0.004$, with 12 channels below the predict-the-mean baseline). We further discuss this in \S4 (Figure~\ref{fig:mse_comparison}).
`````

**REPLACE:**

`````latex
We run three RTRBM variants at $n_v = 80$, $n_h = 64$, CD-1, $T = 20$, for 30 epochs and ten seeds, changing the visible unit parameterization: Bernoulli units on min--max scaled data, and fixed-variance and learned-variance Gaussian units on standardized data. Aggregate MSE is not comparable across these (the Bernoulli model's MSE is computed against binary samples and its data are on a different scale), so we compare held-out per-channel $R^2$ computed from the mean reconstruction. The Bernoulli model reaches a median $R^2$ of $0.09 \pm 0.03$ (28 of 80 channels below the predict-the-mean baseline), the fixed-variance Gaussian model $0.57 \pm 0.02$, and RTVarianceGaussianRBM $0.61 \pm 0.01$. The paired difference between the learned- and fixed-variance models is $+0.04$ (95\% CI $[+0.025, +0.056]$) in median $R^2$ and $-189$ in held-out MSE ($539 \pm 27$ versus $728 \pm 21$; CI $[-199, -177]$). The advantage of the learned variance is concentrated in the 34 muscle-activation channels (median $R^2$ 0.56 versus 0.18), while the fixed-variance model is better on joint positions (0.93 versus 0.86). With the learned variance, joint kinematics reconstruct well (median $R^2$ 0.86 for positions and 0.76 for velocities), muscle activations moderately (0.56), and on average 1.8 of 80 channels fall below the predict-the-mean baseline (Figure~\ref{fig:mse_comparison}).
`````

## 14. Figure 1 caption

_Note: Use final_figures/fig1_training_curves.png (replaces fig1_training_mse_comparison.png)._

**FIND:**

`````latex
Final MSE: Bernoulli (blue) 347.96, fixed-variance Gaussian (red) 1072.30, RTVarianceGaussianRBM (green) 1118.48. Lower aggregate MSE here does not mean a better reconstruction: Bernoulli's binary output is a poor match for continuous kinematic signals, and the fixed-variance Gaussian's lower MSE comes from collapsing low-variance channels to flat lines near their mean rather than reconstructing them. RTVarianceGaussianRBM is the only variant that avoids the other two failure modes (binary output, flat-line collapse), but its own reconstruction is uneven across channel groups --- see \S4 for a per-channel breakdown showing joint kinematics reconstruct well while muscle-activation channels do not. The dashed line marks epoch 15, when $\sigma$ is unfrozen.
`````

**REPLACE:**

`````latex
(a) Training MSE divided by total window variance (mean $\pm$ SD over ten seeds) for the fixed-variance Gaussian (red) and learned-variance Gaussian (green) RTRBMs; the dashed line marks epoch 15, when $\sigma$ is unfrozen. The Bernoulli model is omitted from (a) because its MSE is measured against binary samples. (b) Median per-channel held-out $R^2$ for all three variants (bars: mean $\pm$ SD; dots: individual seeds).
`````

## 15. Sec 3.2, first paragraph

**FIND:**

`````latex
Applying the single-layer RTDBN ($n_h = 64$, $k = 10$) to embeddings from the frozen encoder gives 11{,}220 windows split across 10 populated clusters (675 to 1{,}813 sequences each), with normalized entropy 0.976 and a silhouette score of 0.290.
`````

**REPLACE:**

`````latex
Applying the single-layer RTDBN ($n_h = 64$, $k = 10$) to embeddings from the frozen encoder gives 11{,}220 train+validation windows split across 10 populated clusters (smallest cluster 647--748 windows and largest 1{,}754--2{,}174 across the ten seeds), with normalized entropy $0.978 \pm 0.007$ and a silhouette score of $0.154 \pm 0.013$ (ten seeds). The absolute silhouette is low, indicating overlapping rather than well-separated clusters, as expected for windows sampled along continuous trajectories. We return to what silhouette does and does not measure in \S3.6 and \S4. Cluster agreement with ten equal phase bins is moderate (NMI $0.265 \pm 0.013$), and a linear probe recovers the window's relative position in its episode from the embedding with $R^2 = 0.79 \pm 0.04$.
`````

## 16. Sec 3.2, PCA sentence

**FIND:**

`````latex
Moreover, PCA on the 64-dimensional embeddings puts 56.3\% of the variance on the first principal component (Figure~\ref{fig:pca}).
`````

**REPLACE:**

`````latex
Moreover, PCA on the 64-dimensional embeddings puts $30.3 \pm 2.6$\% of the variance on the first principal component and $13.4 \pm 1.3$\% on the second (Figure~\ref{fig:pca}, seed 1: 31.1\% and 12.5\%).
`````

## 17. Figure 2 caption

_Note: Use final_figures/fig2_pca.png._

**FIND:**

`````latex
PCA of 64-dimensional RTDBN embeddings for 11{,}220 windows, colored by $k$-means cluster ($k = 10$). PC1 accounts for 56.3\% of variance.
`````

**REPLACE:**

`````latex
PCA of 64-dimensional RTDBN embeddings for 11{,}220 windows (seed 1), colored by $k$-means cluster ($k = 10$). PC1 and PC2 account for 31.1\% and 12.5\% of variance.
`````

## 18. Sec 3.2, cluster-reading paragraphs (two paragraphs)

_Note: Numbers from final_figures/summary.json (seed 1, FIG_SEED fixed in advance)._

**FIND:**

`````latex
Looking at representative windows from the three largest clusters shows a consistent kinematic reading that is organized around reach progress. One cluster (n = 1{,}813) sits at moderate distance from the target and is steadily closing it (mean reach-error norm 0.449 m, falling by 0.094 m in the window versus a population mean of 0.372 m); a second (n = 1{,}710) is already near the target and largely static (mean reach-error norm 0.254 m, falling by only 0.021 m, and the lowest mean muscle-activation norm of the three at 1.467); and a third (n = 1{,}417) is the farthest from the target and closing fastest (mean reach-error norm 0.529 m, falling by 0.115 m, with the highest joint-speed and muscle-activation norms of the three). (Figure~\ref{fig:cluster_examples}).

All 10 clusters show the same reach-progress organization; a more in-depth breakdown is provided in the appendix (Figure~\ref{fig:cluster_supplement}, Table~\ref{tab:cluster_all10}).
`````

**REPLACE:**

`````latex
Looking at representative windows from the three largest clusters (seed 1) shows a kinematic reading organized around distance to the target and closing rate. The largest cluster (n = 2{,}174) is near the target (mean reach-error norm 0.143 m) but still closing it (falling by 0.077 m within the window, versus a population mean reach-error norm of 0.358 m); the second (n = 1{,}370) is also near the target (0.151 m) and nearly static (falling by only 0.018 m, with the lowest mean muscle-activation norm of the three at 1.449); and the third (n = 1{,}344) is far from the target (0.597 m) and closing slowly (0.066 m). (Figure~\ref{fig:cluster_examples}).

Across all 10 clusters, mean reach-error norm falls into three bands (about 0.14--0.23 m, 0.43--0.50 m, and 0.58--0.65 m) and the closing rate varies within each band; the two fastest-closing clusters (n = 877 and n = 700) fall by 0.167 m and 0.157 m and have the highest joint speed (0.090) and tip displacement (0.328) of all ten. A more in-depth breakdown is provided in the appendix (Figure~\ref{fig:cluster_supplement}, Table~\ref{tab:cluster_all10}). These readings are descriptive; they are for one seed, and the cluster identities and sizes differ across seeds.
`````

## 19. Figure 3 caption

_Note: Use final_figures/fig3_examples.png (rename to fig3_cluster_examples.png)._

**FIND:**

`````latex
Five example windows from each of the three largest clusters (rows), cluster sizes 1{,}813, 1{,}710, and 1{,}417, across four observation-derived channels (columns): reach-error norm, joint-speed norm, muscle-activation norm, and tip displacement from the start of the window. Thin lines are individual windows, while the bold line is the per-cell mean.
`````

**REPLACE:**

`````latex
Eight randomly drawn example windows from each of the three largest clusters (rows; seed 1), cluster sizes 2{,}174, 1{,}370, and 1{,}344, across four observation-derived channels (columns): reach-error norm, joint-speed norm, muscle-activation norm, and tip displacement from the start of the window. Thin lines are individual windows, while the bold line is the per-cell mean.
`````

## 20. Sec 3.3 Test Split Generalization (whole paragraph)

_Note: Old 'training MSE 1118.48 vs test 1100.9' compared a CD-time mean reconstruction with the reconstruct() estimator; replaced by val-vs-test, same estimator._

**FIND:**

`````latex
We apply the trained encoder and $k$-means centroids from the training split to the 15 held-out test episodes, which played no role in training or hyperparameter selection. The split yields 1{,}980 windows, with reconstruction MSE at 1100.9 compared to 1118.48 on training; test reconstruction is actually about 1.6\% lower than training, which is consistent with no overfitting. All 10 clusters stay populated, the normalized entropy is 0.952, and silhouette score is 0.290 on training and validation. This indicates stable clustering under an episode-disjoint split within our simulation setting.
`````

**REPLACE:**

`````latex
We apply the trained encoder and $k$-means centroids from the training split to the 15 held-out test episodes, which played no role in training; the learning rate was selected on validation episodes, using a single seed. The split yields 1{,}980 windows. Held-out reconstruction MSE, computed with the same procedure on both sets, is $539 \pm 27$ on the test episodes and $547 \pm 29$ on the validation episodes, which is consistent with no overfitting to the training episodes. (The training MSE logged during contrastive-divergence training, $509 \pm 13$, is computed differently and is not directly comparable.) All 10 clusters stay populated on the test windows, the normalized entropy is $0.952 \pm 0.031$, and the silhouette score is $0.170 \pm 0.018$ on the test windows versus $0.154 \pm 0.013$ on train+validation. This indicates that the clustering is stable under an episode-disjoint split within our simulation setting.
`````

## 21. Sec 3.4 Ablation: table + both explanatory paragraphs (replace from '\begin{table}[t]\n\caption{Ablation results.' through the paragraph ending 'sit inside this gentle gradient.')

_Note: Numbers from notes/RESULTS_ablation_TH.txt. IMPORTANT: Table content generated from ablation_table.json._

**FIND:**

`````latex
\begin{table}[t]
\caption{Ablation results. All configurations produce 10 populated clusters. Bold marks the best silhouette in each group.}
\label{tab:ablation}
\begin{center}
\begin{tabular}{lrrr}
\toprule
Configuration & Final MSE & Silhouette & $H_{\text{norm}}$ \\
\midrule
$T=10$, $n_h=64$ & 565.8 & \textbf{0.309} & 0.993 \\
$T=20$, $n_h=64$ & 1118.48 & 0.289 & 0.977 \\
$T=30$, $n_h=64$ & 1689.2 & 0.271 & 0.977 \\
$T=40$, $n_h=64$ & 2290.9 & 0.279 & 0.971 \\
\midrule
$T=20$, $n_h=32$  & 1162.0 & \textbf{0.308} & 0.982 \\
$T=20$, $n_h=64$  & 1118.48 & 0.289 & 0.977 \\
$T=20$, $n_h=128$ & 1096.7 & 0.271 & 0.973 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

Reconstruction MSE rises with $T$ because error accumulates over more steps. Silhouette score is highest at the shortest window tested ($T = 10$: 0.309) and declines through $T = 30$ (0.271), ticking back up slightly at $T = 40$ (0.279). This is overall a mild decline, and none of these differences are large relative to a single run per configuration.

For hidden size, MSE stays nearly flat across configurations (1097--1162), and silhouette declines monotonically as $n_h$ grows, from 0.308 at $n_h = 32$ to 0.271 at $n_h = 128$ ($n_h = 64$ in between at 0.289). Entropy moves in the same direction as silhouette (0.982 down to 0.973), so there is no separation-versus-balance tension to report at this data scale. The values used throughout the rest of this paper, $T = 20$, $n_h = 64$, sit inside this gentle gradient.
`````

**REPLACE:**

`````latex
\begin{table}[t]
\caption{Ablation results (five seeds, mean; learning rates selected at $T=20$, $n_h=64$ and not re-tuned). Test MSE is summed over the window ($\pm$ SD over seeds); MSE$/(Tn_v)$ divides it by $T \times 80$ to make window lengths comparable; $R^2$ is the median per-channel held-out value. All configurations produce 10 populated clusters.}
\label{tab:ablation}
\begin{center}
\begin{tabular}{lrrrrr}
\toprule
Configuration & Test MSE & MSE$/(Tn_v)$ & Median $R^2$ & Silhouette & $H_{\text{norm}}$ \\
\midrule
$T=10$, $n_h=64$ & 276 $\pm$ 14 & 0.345 & 0.610 & 0.148 & 0.976 \\
$T=20$, $n_h=64$ & 533 $\pm$ 26 & 0.333 & 0.610 & 0.153 & 0.978 \\
$T=30$, $n_h=64$ & 807 $\pm$ 65 & 0.336 & 0.602 & 0.143 & 0.969 \\
$T=40$, $n_h=64$ & 1034 $\pm$ 50 & 0.323 & 0.608 & 0.140 & 0.975 \\
\midrule
$T=20$, $n_h=32$ & 835 $\pm$ 49 & 0.522 & 0.549 & 0.212 & 0.974 \\
$T=20$, $n_h=64$ & 533 $\pm$ 26 & 0.333 & 0.610 & 0.153 & 0.978 \\
$T=20$, $n_h=128$ & 466 $\pm$ 64 & 0.291 & 0.678 & 0.141 & 0.977 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

Window length has almost no effect once reconstruction error is normalized by the window size: MSE$/(Tn_v)$ is 0.32--0.35 and median $R^2$ is 0.60--0.61 for every $T$, and silhouette varies only between 0.140 and 0.153 (within roughly one seed SD). Hidden size matters for reconstruction: median held-out $R^2$ rises from 0.549 at $n_h = 32$ to 0.610 at $n_h = 64$ and 0.678 at $n_h = 128$. Silhouette moves in the opposite direction (0.212, 0.153, 0.141), as does the first principal component's share of variance. In this ablation, as in the model comparison below, the configuration that reconstructs best has the lowest silhouette; we therefore do not read the silhouette values as evidence that smaller models are better, and the earlier statement that $n_h = 64$ is preferable to $n_h = 128$ is not supported.
`````

## 22. Sec 3.5 W'=0: table + paragraph

_Note: Seed-level numbers: notes/RESULTS_seeds_final.txt; diagnostics: wprime_diag_final.json and wprime_diag_ceiling.json. I removed the last-hidden-state readout sentence (not re-run). The 'W' grows to tens' claim: probe full_lr1 |W'|=56 (seed 42, 30 epochs) and full_lr03 35._

**FIND:**

`````latex
\begin{table}[h]
\caption{$\mathbf{W}'=0$ ablation. Identical data, seed, and training schedule to the canonical model; only $\mathbf{W}'$ is zeroed and frozen.}
\label{tab:wprime0}
\begin{center}
\begin{tabular}{lrr}
\toprule
 & Canonical ($\mathbf{W}'$ free) & $\mathbf{W}'=0$ \\
\midrule
Final MSE & 1118.48 & 1118.51 \\
Trainval silhouette & 0.290 & 0.288 \\
Trainval entropy & 0.976 & 0.977 \\
Test silhouette & 0.290 & 0.291 \\
Test entropy & 0.952 & 0.954 \\
PC1 variance & 56.3\% & 57.2\% \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

Each metric in Table~\ref{tab:wprime0} is statistically indistinguishable between the two models. However, this is not because $\mathbf{W}'$ fails to learn or influence computation; in the canonical model, $\|\mathbf{W}'\|_F = 0.70$ against $\|\mathbf{W}\|_F = 2.38$, and holding a frame fixed while varying its preceding hidden state, changes the resulting hidden-unit probabilities by a nontrivial amount (mean $\ell_2$ difference of 0.024 across 64 dimensions in $[0,1]^{64}$). Comparing the two models' cluster assignments confirms that they converge to nearly the same partition regardless, as the Adjusted Rand Index is 0.977 and normalized mutual information is 0.970 between the recurrent and non-recurrent $k=10$ clusterings, which is close to the 0.994/0.990 ceiling obtained by clustering the same embeddings twice with different $k$-means seeds. A linear regression predicting the recurrent model's 64-dimensional embedding from the non-recurrent model's embedding achieves $R^2 = 0.9998$, so the two representations are almost perfectly linearly equivalent. This is not an artifact of mean-pooling specifically; repeating the comparison with the last hidden state $\hat{\mathbf{h}}_T$ as the readout instead of the window mean gives the same result (trainval silhouette 0.289 recurrent versus 0.291 non-recurrent). We return to why in \S4.
`````

**REPLACE:**

`````latex
\begin{table}[h]
\caption{$\mathbf{W}'=0$ ablation (ten seeds, mean $\pm$ SD; models paired by seed). Identical data, split, and training schedule to the canonical model; only $\mathbf{W}'$ is zeroed and frozen (verified exactly zero).}
\label{tab:wprime0}
\begin{center}
\begin{tabular}{lrr}
\toprule
 & Canonical ($\mathbf{W}'$ free) & $\mathbf{W}'=0$ \\
\midrule
Test MSE & $539 \pm 27$ & $538 \pm 31$ \\
Median channel $R^2$ (test) & $0.608 \pm 0.012$ & $0.615 \pm 0.018$ \\
Trainval silhouette & $0.154 \pm 0.013$ & $0.149 \pm 0.010$ \\
Trainval entropy & $0.978 \pm 0.007$ & $0.980 \pm 0.006$ \\
Test silhouette & $0.170 \pm 0.018$ & $0.174 \pm 0.018$ \\
Test entropy & $0.952 \pm 0.031$ & $0.951 \pm 0.027$ \\
PC1 variance & $30.3 \pm 2.6$\% & $29.2 \pm 3.8$\% \\
Probe $R^2$: phase & $0.786 \pm 0.044$ & $0.779 \pm 0.054$ \\
Probe $R^2$: reach trend & $0.365 \pm 0.037$ & $0.376 \pm 0.043$ \\
Probe $R^2$: joint speed & $0.790 \pm 0.088$ & $0.825 \pm 0.057$ \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

No metric in Table~\ref{tab:wprime0} differs between the two models: the paired difference in test MSE ($\mathbf{W}'=0$ minus canonical) is $-1.2$ (95\% bootstrap CI $[-19.0, +14.6]$, paired $t$ $p = 0.90$), in median $R^2$ $+0.006$ (CI $[-0.005, +0.017]$), and in test silhouette $+0.004$; no probe difference has a confidence interval excluding zero (joint speed: $+0.034$, CI $[-0.005, +0.087]$). Because the CIs are narrow, a benefit of $\mathbf{W}'$ larger than about 19 units of test MSE (3.5\%) or 0.005 in median $R^2$ can be excluded at this sample size. This is not because $\mathbf{W}'$ fails to move: in a diagnostic repeat of seeds 1--3 with the trained models retained, $\|\mathbf{W}'\|_F$ grows from its initial value of about 0.65 to $1.99$ against $\|\mathbf{W}\|_F = 15.9$, and holding a frame fixed while swapping in another sample's previous hidden state changes the hidden-unit probabilities by a mean $\ell_2$ of $0.060$ (64 dimensions in $[0,1]^{64}$). However, the recurrent term accounts for only $0.01$--$0.02$\% of the variance of the hidden pre-activations, so it is nearly inert. The recurrent and non-recurrent models do not converge to identical partitions: the Adjusted Rand Index between their $k=10$ clusterings is $0.62$, $0.69$ and $0.84$ for the three seeds (NMI $0.69$, $0.73$, $0.84$), against ceilings of $0.83$, $0.99$ and $0.99$ obtained by re-clustering the same embeddings with a different $k$-means seed, and a linear regression from the non-recurrent embedding to the recurrent one achieves $R^2$ of $0.94$--$0.97$. The two representations are therefore similar but not identical; we did not run the control (two independent trainings of the same model) needed to say how much of that difference is due to $\mathbf{W}'$ rather than training noise. We return to why recurrence does not help in \S4.

As a sensitivity check, giving $\mathbf{W}'$ the same learning rate as the other weights (instead of $0.01\times$; five seeds) grows $\|\mathbf{W}'\|_F$ to tens (35--56 in single-seed probe runs), raises held-out MSE by $199$ (95\% CI $[+145, +248]$), and lowers median $R^2$ by $0.035$, while nominally raising the reach-trend probe by $0.090$ (CI $[+0.042, +0.135]$) and the joint-speed probe by $0.080$ (CI $[-0.013, +0.167]$); none of the probe differences survives Holm correction, and we regard this as an exploratory trade-off, not a benefit.
`````

## 23. Sec 3.6 Alternative memory: intro paragraph (first two sentences retained; replace 'while keeping data, seed, and training schedule constant')

**FIND:**

`````latex
Therefore, we test two mechanisms against the $\mathbf{W}'=0$ configuration while keeping data, seed, and training schedule constant.
`````

**REPLACE:**

`````latex
Therefore, we test two mechanisms against the $\mathbf{W}'=0$ configuration while keeping data, splits, and training schedule constant (ten seeds, paired). The gated recurrence also needs a control that separates memory from capacity: its gates form a nonlinear per-frame function of $v_t$ that the plain RTRBM lacks, so we additionally train a gated model whose gates see only the current frame (history zeroed), which keeps that capacity but has no memory.
`````

## 24. Sec 3.6 Alt memory: table

_Note: Values from notes/RESULTS_table_values.txt (fullc n=8)._

**FIND:**

`````latex
\begin{table}[h]
\caption{Alternative memory mechanisms compared against the canonical/$\mathbf{W}'=0$ model of Table~\ref{tab:wprime0}. Identical data, seed, and training schedule.}
\label{tab:altmemory}
\begin{center}
\begin{tabular}{lrrr}
\toprule
 & Canonical / $\mathbf{W}'=0$ & Gated & CRBM-style ($N=5$) \\
\midrule
Final MSE (train) & 1118.5 & 1098.0 & 1106.3 \\
Test MSE & 1100.9 & 1083.7 & 1116.0 \\
Median channel $R^2$ (test) & 0.042 & 0.065 & 0.030 \\
Trainval silhouette & 0.288 & 0.261 & \textbf{0.347} \\
Test silhouette & 0.291 & 0.285 & \textbf{0.341} \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
`````

**REPLACE:**

`````latex
\begin{table}[h]
\caption{Alternative memory mechanisms (ten seeds, mean $\pm$ SD, paired by seed). The full CRBM adds a dynamic visible bias and is trained with PCD; 2 of its 10 seeds diverged and are excluded (mean over 8). Probe columns are ridge-probe $R^2$ on test embeddings.}
\label{tab:altmemory}
\begin{center}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrr}
\toprule
 & $\mathbf{W}'=0$ & Gated & Gated, no memory & CRBM-style ($N=5$) & Full CRBM \\
\midrule
Test MSE & $538 \pm 31$ & $468 \pm 34$ & $471 \pm 20$ & $697 \pm 26$ & $569 \pm 23$ \\
Median channel $R^2$ & $0.615 \pm 0.018$ & $0.641 \pm 0.010$ & $0.642 \pm 0.012$ & $0.493 \pm 0.017$ & $0.532 \pm 0.010$ \\
Muscle-activation $R^2$ & $0.552 \pm 0.013$ & $0.604 \pm 0.005$ & $0.600 \pm 0.009$ & $0.244 \pm 0.013$ & $0.401 \pm 0.006$ \\
Trainval silhouette & $0.149 \pm 0.010$ & $0.124 \pm 0.005$ & $0.132 \pm 0.007$ & $0.136 \pm 0.004$ & $0.285 \pm 0.016$ \\
Test silhouette & $0.174 \pm 0.018$ & $0.145 \pm 0.017$ & $0.150 \pm 0.013$ & $0.166 \pm 0.014$ & $0.300 \pm 0.027$ \\
Probe: reach trend & $0.376 \pm 0.043$ & $0.360 \pm 0.048$ & $0.372 \pm 0.056$ & $0.377 \pm 0.047$ & $0.127 \pm 0.078$ \\
Probe: joint speed & $0.825 \pm 0.057$ & $0.778 \pm 0.046$ & $0.757 \pm 0.066$ & $0.361 \pm 0.068$ & $0.296 \pm 0.127$ \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
`````

## 25. Sec 3.6 Alt memory: results paragraphs (three paragraphs after the table)

_Note: Stats: notes/RESULTS_seeds_final.txt. gated-canon test_mse -71.7 [-85.8,-57.8]; gnomem-canon -68.6; gated-gnomem -3.10 [-22.7,+16.8]; r2 +0.0330, +0.0335, -0.0005; sil -0.0298 / -0.0225; gated-canon vel_change -0.026 [-0.048,-0.005] p=0.053 Holm 1.0; crbm-w0: test_mse +159.1 [140.2,175.2], r2 -0.1212, speed -0.4638, vel_change -0.0984; fullc-w0: +31.5 [9.3,48.5], reach_trend -0.257, speed -0.526, vel_change -0.174. lr1.0 diverged in 10/10 seeds, lr0.3: seeds 1,7,42 diverged (only 3 tried)._

**FIND:**

`````latex
Gating produces a small reconstruction improvement (test MSE 1083.7 versus 1100.9) at a small cost to clustering separation (test silhouette 0.285 versus 0.291); this implies a roughly neutral result instead of an explicit win for either single metric. With CRBM-style history-conditioning, there is a different trade; we observe a consistent $\sim$20\% improvement in silhouette score (0.341 versus 0.291 on test) at the cost of weaker per-channel reconstruction (median $R^2$ 0.030 versus 0.042), which is concentrated almost entirely in the muscle-activation channels (\S4).

Furthermore, we also attempted to restore the CRBM's full formulation by adding a symmetric dynamic \emph{visible} bias along with the hidden bias above; we trained this with both CD-1 and Persistent Contrastive Divergence \citep{tieleman2008training} to rule out CD-1's data-anchored negative phase as the cause. Neither training procedure was stable at this data's scale (80 visible units, window order 5). The dynamic visible bias's norm and the training MSE grew without bound within 10--20 epochs across the learning rates and weight-decay settings we tried.
`````

**REPLACE:**

`````latex
The gated model lowers held-out MSE by $71$ relative to the canonical model (95\% CI $[-86, -58]$; $-13\%$) and raises median $R^2$ by $0.033$, but so does the gated model with its memory removed ($-69$ and $+0.034$ relative to canonical), and the two gated variants do not differ in test MSE (gated minus no-memory: $-3.1$, CI $[-22.7, +16.8]$), median $R^2$ ($-0.0005$) or any probe. The gain from gating is therefore extra per-frame capacity, not memory. Both gated variants have lower silhouette than the canonical model ($-0.030$ and $-0.023$), and the gate with memory has lower joint-velocity-change probe $R^2$ than the canonical model ($-0.026$, CI $[-0.048, -0.005]$; not significant after Holm correction). The CRBM-style history-conditioned bias is worse than the $\mathbf{W}'=0$ baseline on reconstruction (test MSE $+159$, CI $[+140, +175]$; median $R^2$ $-0.121$, concentrated in the muscle-activation channels, $0.24$ versus $0.55$) and on the joint-speed and velocity-change probes ($-0.46$ and $-0.10$), with no silhouette or reach-trend benefit. Re-running it at the neighbouring learning rate $0.1$ (the lowest validation MSE in the grid by $0.3\%$) gave the same picture (test MSE $701 \pm 26$, median $R^2$ $0.485 \pm 0.021$).

Furthermore, we also trained the CRBM's full formulation, adding a dynamic \emph{visible} bias along with the hidden bias above, with Persistent Contrastive Divergence \citep{tieleman2008training}. Earlier versions of this work reported that this was unstable under both CD-1 and PCD; that result was obtained with an incorrect sign in the Gaussian free energy and is retracted. With the corrected energy the model trains, but only at small learning rates: every run at learning rate $1.0$ (ten seeds) and all three runs tried at $0.3$ diverged to non-finite values within two epochs, and at the selected rate of $0.01$ two of ten seeds diverged (at epochs 15 and 20). Among the eight converged seeds the model reconstructs better than the CRBM-style model without the visible bias (test MSE $569 \pm 23$ versus $697 \pm 26$) but worse than $\mathbf{W}'=0$ (paired difference $+32$, CI $[+9, +48]$), and its silhouette is much higher ($0.285$ versus $0.149$) while its reach-trend, joint-speed and velocity-change probes are much lower ($-0.26$, $-0.53$ and $-0.17$ relative to $\mathbf{W}'=0$; Holm-significant). Because the dynamic visible bias is a linear function of the five preceding raw frames, this model is partly an autoregressive predictor rather than an encoder, so its reconstruction and probe numbers are not comparable to the others.
`````

## 26. NEW Sec 3.7 (insert immediately before '\subsection{Number of Clusters}')

_Note: Source: notes/RESULTS_partial_observability.txt. Holm over the 9 primary tests. Pre-registration file exists and is dated before the runs._

**FIND:**

`````latex
\subsection{Number of Clusters}

We sweep
`````

**REPLACE:**

`````latex
\subsection{Partial Observability: Does Memory Help When Velocity Is Hidden?}
\label{sec:partial}

The Discussion's explanation for the null recurrence result is that joint positions and velocities together make each frame a complete Markov state, so history has nothing to add. This predicts that memory should help once the velocity channels are removed from the input. We tested this prediction with an experiment specified before it was run (notes/PREREGISTRATION\_partial\_observability.md in the repository): the 20 joint-velocity channels are dropped from the model input (60 input channels), all other settings, seeds (1--10) and hyperparameters are those of the main experiment (not re-tuned), and probe targets are computed from the full held-out windows, so velocity is never seen by the model. The primary endpoints were the ridge-probe $R^2$ for the final-frame joint-velocity vector, mean joint speed, and the change in joint velocity over the window, for three paired comparisons: $\mathbf{W}'$ free versus $\mathbf{W}'=0$, gated versus gated without memory, and CRBM-style versus $\mathbf{W}'=0$, with Holm correction over the nine primary tests.

\begin{table}[h]
\caption{Velocity-masked input (ten seeds, mean $\pm$ SD). Probe columns are test $R^2$ for velocity quantities the model never observes; test MSE is over the 60 observed channels.}
\label{tab:masked}
\begin{center}
\begin{tabular}{lrrrr}
\toprule
 & Final-frame velocity & Joint speed & Velocity change & Test MSE \\
\midrule
Canonical ($\mathbf{W}'$ free) & $0.258 \pm 0.047$ & $0.277 \pm 0.079$ & $0.320 \pm 0.060$ & $418 \pm 45$ \\
$\mathbf{W}'=0$ & $0.251 \pm 0.048$ & $0.274 \pm 0.080$ & $0.335 \pm 0.050$ & $399 \pm 24$ \\
Gated & $0.279 \pm 0.037$ & $0.231 \pm 0.078$ & $0.290 \pm 0.045$ & $339 \pm 14$ \\
Gated, no memory & $0.273 \pm 0.030$ & $0.274 \pm 0.107$ & $0.330 \pm 0.057$ & $343 \pm 20$ \\
CRBM-style & $0.251 \pm 0.036$ & $0.257 \pm 0.086$ & $0.295 \pm 0.039$ & $541 \pm 24$ \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

Masking removes most of the information about speed (the canonical model's speed probe falls from $0.79$ to $0.28$), but no memory mechanism recovers it (Table~\ref{tab:masked}). Canonical minus $\mathbf{W}'=0$: $+0.007$, $+0.003$, $-0.015$ for the three endpoints (all CIs contain zero; Holm $p = 1$). Gated minus no-memory: $+0.005$ (final-frame velocity), $-0.043$ (speed; 95\% CI $[-0.078, -0.003]$, $p = 0.065$) and $-0.040$ (velocity change; CI $[-0.067, -0.011]$, $p = 0.032$), neither significant after Holm correction ($p = 0.46$ and $0.25$) and both in the direction opposite to a memory benefit. CRBM-style minus $\mathbf{W}'=0$: $0.000$ and $-0.017$ (not significant) and $-0.040$ for velocity change (CI $[-0.055, -0.025]$; Holm $p = 0.009$), i.e., worse. The prediction that memory helps under partial observability is therefore not supported. This experiment does not identify why: candidates include the very small contribution of the recurrent term (\S3.5), the short 20-step window, and the fact that hyperparameters were tuned on the fully observed input.

\subsection{Number of Clusters}

We sweep
`````

## 27. Sec 3.8 Number of Clusters paragraph

_Note: Numbers: final_figures/summary.json (seed 1)._

**FIND:**

`````latex
Silhouette declines overall, from 0.421 at $k = 2$ down to 0.236 at $k = 20$, although not perfectly monotonically; small upticks appear at $k=8$, $k=12$, and $k=20$, on the order of the run-to-run noise expected from a single $k$-means fit per $k$. The downward trend is expected for data on a low-dimensional manifold, where this metric tends to favor coarser partitions \citep{hayashi2025locomotion}. The within-cluster sum of squares decreases across the full range with no sharp elbow at any single $k$; $k = 10$ is not distinguished by an inertia elbow in this sweep, but every value of $k$ tested populates all $k$ clusters, and it matches the fixed clustering resolution used throughout the rest of the paper's comparisons.
`````

**REPLACE:**

`````latex
Silhouette declines overall, from 0.247 at $k = 2$ down to 0.142 at $k = 20$ (seed 1) and is roughly flat at 0.14--0.16 for $k \geq 7$, with small upticks (for example at $k = 8$, $10$, $13$, and $20$) on the order of the run-to-run noise expected from a single $k$-means fit per $k$. The downward trend is expected for data on a low-dimensional manifold, where this metric tends to favor coarser partitions \citep{hayashi2025locomotion}. The within-cluster sum of squares decreases from 33{,}148 to 17{,}546 across the full range with no sharp elbow at any single $k$; $k = 10$ (silhouette 0.157) is not distinguished by either curve, and it matches the fixed clustering resolution used throughout the rest of the paper's comparisons.
`````

## 28. Figure 4 caption

_Note: Use final_figures/fig4_ksweep.png (it has no red k=10 line; add one in the script if you want it)._

**FIND:**

`````latex
Silhouette score (blue, left) and inertia (orange, right) versus $k$, \texttt{reach\_fixed\_biased\_100}. Silhouette declines overall with minor non-monotonic upticks at $k=8,12,20$. Inertia decreases smoothly with no sharp elbow; the red line marks $k=10$, the value used throughout the rest of the paper.
`````

**REPLACE:**

`````latex
Silhouette score (left) and inertia (right) versus $k$ for the seed-1 canonical model, \texttt{reach\_fixed\_biased\_100}. Silhouette declines overall with minor non-monotonic upticks; inertia decreases smoothly with no sharp elbow. $k=10$ is the value used throughout the rest of the paper.
`````

## 29. NEW Sec 3.9-3.12 (positive control, baselines, one-step prediction, protocol checks): insert immediately before '\section{Discussion}'

_Note: Adds four subsections after the Number of Clusters subsection and its Figure 4. The labels sec:wprime, sec:partial, sec:discussion must exist: the round-1 pairs define sec:wprime (Sec 3.5) and sec:partial (Sec 3.7); add \label{sec:discussion} after \section{Discussion} if it is not there (this REPLACE does so)._

**FIND:**

`````latex
\section{Discussion}
`````

**REPLACE:**

`````latex
\subsection{Order-Sensitive Positive Control}
\label{sec:positive_control}

The ablations above find no benefit from the recurrent connection on the reach data. That could mean that the model cannot use temporal information, or only that this dataset does not reward it. To separate the two, we built a synthetic dataset in which the answer requires frame order. Each of 100 episodes (100 frames, 80 channels) is a point rotating on a circle with a fixed per-episode direction (clockwise or counter-clockwise) and a step of 0.35 rad per frame, observed through a fixed random $80 \times 2$ linear map (rows scaled to unit signal variance) with additive Gaussian noise of standard deviation 0.2 or 0.5. A single frame fixes the phase of the point but not the direction of rotation, so the direction is recoverable only from the order of the frames in a window. Splits, standardisation, window length, learning-rate selection by validation reconstruction error, and probes follow the reach experiments. The primary outcome is the accuracy of a logistic probe for the rotation direction on held-out episodes (chance $= 0.5$), together with the validity checks below, fixed before the experiment was run (\texttt{notes/PREREGISTRATION\_round2.md} in the released code).

Two checks establish that the task measures what it is meant to. Order-free embeddings (the window mean of the raw frames, frame-wise PCA, a frame-wise autoencoder) reach $0.528 \pm 0.040$, $0.522 \pm 0.037$ and $0.522 \pm 0.044$ (ten seeds, noise 0.2), close to chance, whereas a GRU trained directly on the direction label reaches $1.000 \pm 0.000$, so the label is decodable from the frame order. Table~\ref{tab:positive_control} shows the RTRBM variants at their validation-selected learning rate ($0.01$ for all of them on this dataset). None of them encodes the direction: the pre-registered hypothesis that the canonical RTRBM beats the $\mathbf{W}'=0$ model by at least $0.05$ in direction accuracy is not supported (difference $-0.017$, 95\% CI $[-0.039, +0.005]$). The recurrent weights do learn something predictive, however. A one-step-ahead prediction of each frame from the hidden prior alone (before the frame is seen; \S\ref{sec:prediction}) has skill $1 - \mathrm{MSE}/\mathrm{MSE}_{\text{mean}}$ of $0.250 \pm 0.017$ when $\mathbf{W}'$ is trained at the same learning rate as $\mathbf{W}$, against $0.008 \pm 0.003$ for the canonical setting ($\mathbf{W}'$ learning rate $\times 0.01$) and $-0.000 \pm 0.000$ for $\mathbf{W}'=0$; the CRBM-style history conditioning reaches $0.893 \pm 0.030$, and reference predictors reach $0.806 \pm 0.000$ (repeat the last frame), $0.843 \pm 0.004$ (linear autoregression on one frame), $0.958 \pm 0.000$ (five frames) and $0.960 \pm 0.000$ (a trained GRU).

\begin{table}[t]
\caption{Order-sensitive synthetic control (noise 0.2, ten seeds, mean $\pm$ s.d.). Direction accuracy: logistic probe on the window embedding, chance $0.5$. One-step skill: $1 - \mathrm{MSE}/\mathrm{MSE}$ of the train-mean predictor, for frames $t \ge 5$. $\mathbf{W}'$ lr is the multiplier on the learning rate of the recurrent weights.}
\label{tab:positive_control}
\centering
\small
\begin{tabular}{lcc}
\toprule
Model & Direction accuracy & One-step skill \\
\midrule
Window-mean of raw frames (order-free) & $0.528 \pm 0.040$ & -- \\
Frame-wise PCA (order-free) & $0.522 \pm 0.037$ & -- \\
Frame-wise autoencoder (order-free) & $0.522 \pm 0.044$ & -- \\
Causal GRU autoencoder & $0.540 \pm 0.059$ & -- \\
Sequence-to-sequence LSTM autoencoder & $1.000 \pm 0.000$ & -- \\
GRU trained on the direction label (oracle) & $1.000 \pm 0.000$ & -- \\
RTRBM, $\mathbf{W}'=0$ & $0.501 \pm 0.059$ & $-0.000 \pm 0.000$ \\
RTRBM, canonical ($\mathbf{W}'$ lr $\times 0.01$) & $0.484 \pm 0.047$ & $0.008 \pm 0.003$ \\
RTRBM, $\mathbf{W}'$ lr $\times 1$ & $0.508 \pm 0.053$ & $0.250 \pm 0.017$ \\
CRBM-style history conditioning & $0.498 \pm 0.044$ & $0.893 \pm 0.030$ \\
\bottomrule
\end{tabular}
\end{table}

Validation reconstruction error does not reward memory on this dataset: at the selected learning rate the held-out reconstruction error of every RTRBM variant is within 1\% of the noise floor ($\approx 61.5$ for noise 0.2), with or without $\mathbf{W}'$. In an exploratory analysis that was not part of the original plan (we added it after seeing the learning-rate search, and the plan records this), we trained the $\mathbf{W}'=0$ model and the model with $\mathbf{W}'$ at the same learning rate as $\mathbf{W}$ at larger learning rates, which validation error would not select (five seeds each). At learning rate $0.1$ the direction accuracy is $0.741 \pm 0.166$ with $\mathbf{W}'$ against $0.484 \pm 0.021$ without (difference $+0.257$, 95\% CI $[+0.135, +0.378]$); at $0.3$ it is $1.000 \pm 0.000$ against $0.475 \pm 0.037$ (difference $+0.525$, 95\% CI $[+0.496, +0.554]$), at a cost of 21\% higher validation reconstruction error. With noise 0.5 (five seeds) the picture is the same at the validation-selected learning rate: direction accuracy $0.505 \pm 0.015$ with $\mathbf{W}'$ and $0.500 \pm 0.037$ without, one-step skill $0.198 \pm 0.023$ against $-0.000 \pm 0.000$.

We read this as follows. The recurrent connection can carry frame order into the embedding, but only when it is trained hard enough, and a learning rate chosen by reconstruction error does not train it that hard, because reconstruction does not need it. The null on the reach data (\S\ref{sec:wprime}) is therefore a statement about reconstruction-selected RTRBMs and about this dataset, not a proof that the architecture cannot use temporal order. The task is deliberately simple (a one-dimensional latent on a circle) and the learning-rate analysis is exploratory, so we do not claim that the effect carries over to real recordings.

\subsection{Comparison with Non-RBM Baselines}
\label{sec:baselines}

We compared the RTRBM variants with plain non-probabilistic models on the same ten splits, scaling, windows, $k$-means, and probes: PCA on the flattened window or frame by frame, a frame-wise autoencoder, causal GRU and LSTM autoencoders in which each frame is reconstructed from the recurrent state after seeing it (the closest non-probabilistic analogue of the RTRBM), and a sequence-to-sequence LSTM autoencoder whose embedding is the final encoder state. All use 64-dimensional embeddings, the same 30 training epochs, and a learning rate from $\{10^{-3}, 3 \times 10^{-3}\}$ chosen on validation reconstruction error on one seed (Table~\ref{tab:baselines}).

\begin{table}[t]
\caption{RTRBM variants and non-RBM baselines on the held-out reach windows (ten seeds, mean $\pm$ s.d.). MSE is summed over the 20 frames and 80 channels of a window and averaged over windows (the RBM numbers use sampled binary hidden states; the baselines are deterministic). Silhouette is computed on the train and validation episodes ($k=10$). Probe columns are held-out $R^2$ of a ridge probe on the embedding.}
\label{tab:baselines}
\centering
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Model & Test MSE & Median $R^2$ & Silhouette & Phase & Speed & Reach trend \\
\midrule
RTRBM, canonical & $539.5 \pm 26.8$ & $0.608 \pm 0.012$ & $0.154 \pm 0.013$ & $0.786 \pm 0.044$ & $0.790 \pm 0.088$ & $0.365 \pm 0.037$ \\
RTRBM, $\mathbf{W}'=0$ & $538.2 \pm 31.2$ & $0.615 \pm 0.018$ & $0.149 \pm 0.010$ & $0.779 \pm 0.054$ & $0.825 \pm 0.057$ & $0.376 \pm 0.043$ \\
RTRBM, gated & $467.7 \pm 34.2$ & $0.641 \pm 0.010$ & $0.124 \pm 0.005$ & $0.774 \pm 0.032$ & $0.778 \pm 0.046$ & $0.360 \pm 0.048$ \\
CRBM-style conditioning & $697.3 \pm 25.6$ & $0.493 \pm 0.017$ & $0.136 \pm 0.004$ & $0.802 \pm 0.046$ & $0.361 \pm 0.068$ & $0.377 \pm 0.047$ \\
\midrule
PCA, flattened windows & $478.8 \pm 14.4$ & $0.714 \pm 0.020$ & $0.088 \pm 0.002$ & $0.808 \pm 0.030$ & $0.329 \pm 0.079$ & $0.660 \pm 0.033$ \\
PCA, frame-wise & $0.0 \pm 0.0$ & $1.000 \pm 0.000$ & $0.098 \pm 0.003$ & $0.805 \pm 0.033$ & $0.345 \pm 0.069$ & $0.540 \pm 0.047$ \\
Frame-wise autoencoder & $2.3 \pm 0.5$ & $0.998 \pm 0.000$ & $0.077 \pm 0.007$ & $0.803 \pm 0.032$ & $0.327 \pm 0.081$ & $0.531 \pm 0.049$ \\
Causal GRU autoencoder & $2.0 \pm 0.4$ & $0.999 \pm 0.000$ & $0.080 \pm 0.008$ & $0.801 \pm 0.032$ & $0.326 \pm 0.081$ & $0.531 \pm 0.056$ \\
Causal LSTM autoencoder & $2.0 \pm 0.4$ & $0.999 \pm 0.000$ & $0.085 \pm 0.005$ & $0.808 \pm 0.033$ & $0.349 \pm 0.066$ & $0.548 \pm 0.053$ \\
Seq2seq LSTM autoencoder & $583.5 \pm 18.0$ & $0.620 \pm 0.021$ & $0.063 \pm 0.003$ & $0.811 \pm 0.029$ & $0.502 \pm 0.075$ & $0.594 \pm 0.027$ \\
\bottomrule
\end{tabular}}
\end{table}

The RTRBM variants are not competitive reconstructors. Frame-wise PCA with 64 components reconstructs the held-out windows essentially exactly (median $R^2$ 1.000), because the 80 channels are highly redundant, and the autoencoders reach median $R^2$ of at least 0.998, against 0.608 for the canonical RTRBM and at most 0.641 for any RTRBM variant. (Part of the gap is the stochastic binary hidden state used in the RBM's reconstruction; we did not test a deterministic RBM reconstruction.) Silhouette points the other way: every RTRBM variant has a higher silhouette (0.136--0.154) than every baseline (0.063--0.098), and across all 100 model-seed runs in the table (excluding the one-step predictor) silhouette and median $R^2$ are anticorrelated (Spearman $\rho = -0.49$), which supports the caution about silhouette in \S\ref{sec:discussion}. The phase probe does not separate the models (all between 0.77 and 0.81). The baselines are better on the probes for the reach quantities (reach trend: 0.66 for windowed PCA against 0.37 for the canonical RTRBM; paired differences are positive for every baseline, Holm-adjusted $p < 0.001$). The RTRBM embeddings are better on the speed probe (mean absolute joint velocity: 0.79 against at most 0.50 for every baseline; the paired difference of the best baseline is -0.29, 95\% CI [-0.36, -0.21]). The $\mathbf{W}'=0$ model has the same speed probe (0.82), so this is not due to recurrence. We did not test why; a plausible but untested reason is that the sigmoid hidden units respond nonlinearly to velocity magnitude, which a time-mean of near-linear autoencoder codes cannot represent, so speed would be an artifact of mean pooling and of the unit nonlinearity rather than evidence of better temporal modelling. The study therefore cannot claim that RTRBM embeddings are better than simple baselines in general, only that they carry more information about movement speed under this pooling.

\subsection{One-Step-Ahead Prediction}
\label{sec:prediction}

Reconstruction does not need memory, but prediction does. For the models that have a prior over the next hidden state that does not look at the current frame (the RTRBM and the CRBM-style variant; the gated model's gates read the current frame, so it is excluded), we predict each frame $\mathbf{v}_t$ from the history alone as $\mathbf{a} + \mathbf{W}\,\sigma(\mathbf{b} + \mathbf{W}'\mathbf{h}_{t-1})$ (or $\sigma(\mathbf{b} + \mathbf{B}\mathbf{v}_{<t})$ for the CRBM), with $\mathbf{h}_{t-1}$ the posterior mean-field hidden state given the frames up to $t-1$. We score frames $t \ge 5$ of the held-out windows (five seeds, fresh training runs) by the skill $1 - \mathrm{MSE}/\mathrm{MSE}_{\text{mean}}$ against the train-mean predictor (Table~\ref{tab:prediction}).

\begin{table}[t]
\caption{One-step-ahead prediction on the reach data, held-out windows, frames $t \ge 5$ (five seeds, mean $\pm$ s.d.). Skill $= 1 - \mathrm{MSE}/\mathrm{MSE}_{\text{mean}}$; $0$ equals predicting the training mean. The last column is the reconstruction MSE of the same models.}
\label{tab:prediction}
\centering
\small
\begin{tabular}{lcc}
\toprule
Predictor & Skill & Reconstruction MSE \\
\midrule
RTRBM, $\mathbf{W}'=0$ & $-0.072 \pm 0.016$ & $513.6 \pm 27.6$ \\
RTRBM, canonical ($\mathbf{W}'$ lr $\times 0.01$) & $-0.057 \pm 0.016$ & $525.3 \pm 19.9$ \\
RTRBM, $\mathbf{W}'$ lr $\times 1$ & $0.140 \pm 0.021$ & $718.4 \pm 77.1$ \\
CRBM-style history conditioning & $0.081 \pm 0.071$ & $692.4 \pm 26.5$ \\
\midrule
Repeat the last frame & $0.611 \pm 0.022$ & -- \\
Linear autoregression, 1 frame & $0.695 \pm 0.021$ & -- \\
Linear autoregression, 5 frames & $0.700 \pm 0.020$ & -- \\
GRU one-step predictor & $0.659 \pm 0.022$ & -- \\
\bottomrule
\end{tabular}
\end{table}

Training $\mathbf{W}'$ at the learning rate of $\mathbf{W}$ lifts the skill from $-0.072 \pm 0.016$ ($\mathbf{W}'=0$) to $0.140 \pm 0.021$ (difference $+0.213$, 95\% CI $[+0.198, +0.228]$), so the recurrent weights do carry predictive information on the real data too, but at a cost: reconstruction MSE rises from $513.6 \pm 27.6$ to $718.4 \pm 77.1$. The canonical setting is hardly different from $\mathbf{W}'=0$ (difference $+0.015$, 95\% CI $[+0.012, +0.020]$; both are below the train-mean predictor). Every RBM-based predictor is far below the trivial predictor that repeats the last frame ($0.611 \pm 0.022$) and the linear autoregression ($0.700 \pm 0.020$), so the RTRBM is not useful as a forecaster on smooth kinematics at this scale. Table~\ref{tab:prediction} describes fresh reruns of the models, not the ten-seed runs of the other tables.

\subsection{Checks on the Training Protocol}
\label{sec:checks}

Three further checks bear on the protocol used throughout. \emph{Negative particle.} The Gibbs chain feeds a sampled visible state from $\mathcal{N}(\text{mean}, \sigma^2)$ to the negative phase. Using the noise-free mean instead (the common mean-field shortcut) fails for the learned-variance model: with the learning rate re-selected on validation error among $\{0.1, 0.3, 1, 3\}$ (the best was $1$), five seeds give a held-out reconstruction error of $1397 \pm 24$ against $533 \pm 26$ for the sampled particle, a mean variance parameter of 6.65 against 0.58 (the clamp is at 10), and a median per-channel $R^2$ of -0.21 against 0.61. Without the sampled spread the negative-phase energy lacks the variance term and the variance parameter is pushed upward. \emph{Learning-rate selection.} Re-selecting the learning rate of the canonical model on three fresh seeds (different splits from the ten evaluation seeds), validation error chose $1$ on every seed (mean validation MSE 559 at $1$, 777 at $0.3$, 886 at $3$). \emph{Clustering reproducibility.} Two independent training runs with the same seed and configuration produce $k$-means partitions with an adjusted Rand index (ARI) of $0.67 \pm 0.04$ (canonical) and $0.66 \pm 0.04$ ($\mathbf{W}'=0$), the same level as the ARI between the canonical and the $\mathbf{W}'=0$ partitions of the same seed ($0.64 \pm 0.04$; five seeds). The difference between the two partitions is thus no larger than the variation between repeated runs of one model, which is consistent with the finding that $\mathbf{W}'$ does not change the clustering.

\section{Discussion}
\label{sec:discussion}
`````

## 30. Discussion, paragraph 1

_Note: Spearman from notes/RESULTS_silhouette_vs_r2.txt (n=98 runs, excludes ablation T/H, no-warmup, kept runs, masked runs)._

**FIND:**

`````latex
The strongest result here is the silhouette score on test data: 0.290 against 0.290 on training and validation, which is only a gap of 0.0005. The $k$-means centroids sort 15 unseen episodes into the same 10 groups, with almost no degradation, which signifies that the clusters capture authentic properties of the reaching movement.
`````

**REPLACE:**

`````latex
Two results are robust across ten seeds. First, learned-variance Gaussian visible units reconstruct held-out windows substantially better than Bernoulli or fixed-variance units (median $R^2$ 0.61 versus 0.09 and 0.57), and the two-phase variance schedule improves on learning the variance from the start. Second, the clusters transfer to unseen episodes: the $k$-means centroids sort 15 held-out episodes into the same 10 groups with test silhouette at least as high as on the training episodes ($0.170 \pm 0.018$ versus $0.154 \pm 0.013$) and held-out reconstruction error as low as on validation episodes, which indicates that the clusters reflect properties of the reaching movement rather than of individual episodes. Silhouette itself needs caution here. Across the 98 trained model runs in this study, silhouette is anticorrelated with median held-out $R^2$ (Spearman $\rho = -0.58$) and uncorrelated with the phase probe ($\rho = 0.01$): the models with the highest silhouette are the least well-trained or least expressive ones (an under-trained learning rate of 0.001: silhouette 0.355, median $R^2$ 0.01, first principal component 90\% of variance; the Bernoulli model: 0.399 and 0.09), while the best reconstructing models have silhouette near 0.15. We therefore use reconstruction $R^2$ and probes, not silhouette, to compare models.

The comparison with non-RBM baselines (\S\ref{sec:baselines}) limits what can be claimed for the model family. PCA and autoencoders reconstruct the held-out windows nearly perfectly (median $R^2$ at least 0.998), the baselines are better on the reach probes, and the RTRBM embeddings are better only on the speed probe, which the $\mathbf{W}'=0$ model reproduces. The benefits that remain are specific to the RTRBM family (learned variance over Bernoulli or fixed-variance units, the variance warmup), not to RTRBMs over other representation learners.
`````

## 31. Discussion, paragraph 2 (PCA)

_Note: Check 'PC1+PC2' = 0.303+0.134 = 0.437._

**FIND:**

`````latex
The dominant first principal component (56.3\% of variance, 94.6\% cumulative with PC2) is expected, given the task setup. Every episode reaches toward the same fixed target, so episodes share the same kinematic arc and differ only in timing and starting position. The encoder maps windows from the same phase of different episodes to nearby points, so the arc through embedding space comes out as 1D. This is a useful property as the clusters end up corresponding to time-ordered movement phases, thus making results interpretable.
`````

**REPLACE:**

`````latex
The first principal component carries $30.3 \pm 2.6$\% of the embedding variance (43\% with PC2), much less than the 56\% reported for the under-trained models in earlier versions of this work. Every episode reaches toward the same fixed target, so episodes share a kinematic arc and differ mainly in timing and starting position, and the embeddings of windows from the same phase of different episodes lie near each other: a linear probe recovers the window's relative position in its episode with $R^2 = 0.79$, although cluster--phase NMI is only $0.27$, so the clusters are not simply time bins.
`````

## 32. Discussion, paragraph 3 (Newtonian completeness explanation of W'=0)

**FIND:**

`````latex
This structure also explains the $\mathbf{W}'=0$ result (\S3.5). For a system governed by Newtonian dynamics, position and velocity together constitute a complete description of the instantaneous state; knowing both is sufficient to determine the system's future evolution, independent of how it arrived there \citep{goldstein2002classical}. Our 80-dimensional observation provides both directly (\texttt{qpos} and \texttt{qvel}, 40 of 80 channels) at every single frame, alongside reach error and tip position. This is the classical condition under which memory provably cannot improve a fully-observed Markov decision process: an optimal memoryless policy always exists when the current state is completely observed \citep{suttonbarto2018reinforcement}. The near-perfect linear equivalence between the recurrent and non-recurrent embeddings (\S3.5) is consistent with this, as whatever history-dependent computation $\mathbf{W}'$ performs, it operates on a per-frame signal that already nearly determines the task-relevant state and therefore leaves little for temporal integration to add. This pattern has also been shown in other memoryless models, which match or exceed more complex temporal architectures on time series with strong local structure \citep{zeng2023transformers}. We expect this to look different on data where the state is only partially observed per frame, such as real inertial-sensor recordings where individual channels can be noisy or missing. We therefore see this as a natural test for the real-data extensions of this pipeline.
`````

**REPLACE:**

`````latex
One candidate explanation for the $\mathbf{W}'=0$ result (\S\ref{sec:wprime}) is that, for a system governed by Newtonian dynamics, position and velocity together constitute a complete description of the instantaneous state \citep{goldstein2002classical}, and our 80-dimensional observation provides both at every frame (\texttt{qpos} and \texttt{qvel}, 40 of 80 channels), alongside reach error and tip position. Under full observability an optimal memoryless policy exists for a Markov decision process \citep{suttonbarto2018reinforcement}, and memoryless models are known to match more complex temporal architectures on time series with strong local structure \citep{zeng2023transformers}. We tested the direct prediction of this explanation, that memory should help once velocity is hidden (\S\ref{sec:partial}), and it was not supported, so the complete-state explanation is not established by our data. The additional experiments point to a more proximate cause. The synthetic control (\S\ref{sec:positive_control}) shows that the recurrent connection can encode frame order when its weights are trained at a learning rate of $0.3$ (direction accuracy 1.00 against 0.47 for $\mathbf{W}'=0$), but a learning rate chosen by validation reconstruction error ($0.01$ there) does not train it that far, because reconstruction can be solved without memory (every variant reaches the noise floor). On the reach data the same holds: reconstruction does not reward $\mathbf{W}'$, and when $\mathbf{W}'$ is trained as fast as $\mathbf{W}$ it learns some predictive structure (one-step skill 0.14 against -0.07, \S\ref{sec:prediction}) while reconstruction gets worse. We therefore interpret the null as a property of reconstruction-based training and model selection on this dataset, not as evidence that recurrence cannot help. Whether a training objective that rewards prediction (for example a lower contrastive-divergence weight on reconstruction, or a prediction loss added to the energy) changes this is untested, as is partially observed real-sensor data.
`````

## 33. Discussion, paragraph 4 (gated/CRBM interpretation)

**FIND:**

`````latex
We test this directly (\S3.6): a gated RTRBM variant gives a small reconstruction gain at a small cost to clustering separation, a roughly neutral result, while a CRBM-style mechanism that conditions on a fixed window of past frames \citep{taylor2006modeling} rather than a recurrent state gives a clearer, one-directional improvement in cluster separation at some cost to reconstruction. Neither result overturns the argument above -- both mechanisms are still operating on the same fully-observed per-frame signal -- but it narrows what remains open: whether either mechanism's benefit holds, and grows, under genuine partial observability, where memory is more likely to matter than it does here.
`````

**REPLACE:**

`````latex
We test this directly (\S3.6, \S3.7): a gated RTRBM variant lowers reconstruction error by 13\%, but a gated variant with its memory removed does the same, so the gain is capacity, not memory; a CRBM-style mechanism that conditions on a fixed window of past frames \citep{taylor2006modeling} rather than a recurrent state reconstructs worse than the memoryless baseline and does not improve the probes, including when velocity is hidden. What remains open is whether any of these mechanisms helps on data whose state is only partially observed for reasons other than a masked channel subset, such as real inertial-sensor recordings, or with longer windows.
`````

## 34. Discussion, paragraph 5 (n_h sentence)

**FIND:**

`````latex
The fact that $n_h = 64$ beats $n_h = 128$ at this data scale is a consequence of the same limitation: with a near-1D structure, 128 dimensions is much more room than needed, and the extra space fills with noise.
`````

**REPLACE:**

`````latex
Larger hidden layers reconstruct better in our ablation (median $R^2$ 0.68 at $n_h = 128$ versus 0.61 at 64) even though their silhouette is lower (\S3.4).
`````

## 35. Discussion, IIC paragraph: unverified counts

_Note: The 8/10 vs 10/10 counts come from an earlier encoder and an unsaved script; do not quote them unless re-run (needs SIT-FUSE's IIC head)._

**FIND:**

`````latex
Specifically, the IIC head activates only 8 of the 10 clusters at the default loss weighting ($\lambda = 1$), rising to 10 of 10 when the marginal-entropy term is weighted more heavily ($\lambda = 3$). In our case,
`````

**REPLACE:**

`````latex
We did not re-evaluate the IIC head against the final encoders in this study. In our case,
`````

## 36. Discussion, last paragraph (muscle activation)

_Note: Retracts the 'i.i.d. noise' explanation (act R2 now 0.558+-0.008)._

**FIND:**

`````latex
The muscle-activation reconstruction gap (\S3.1) is plausibly a consequence of the data-generating process rather than a limitation of the model architecture: unlike joint positions and velocities, which integrate smoothly over time and are therefore highly predictable from a window's own recent history, the muscle-activation channels are driven directly by the momentum-biased policy (\S2.6), which is predominantly random at each timestep. A channel whose value is close to i.i.d. noise conditioned on the recent window is not reconstructable by any encoder, regardless of capacity. This is testable: a task-directed or trained controller, where muscle activation is itself a smooth function of the movement plan, would be expected to close this gap substantially, and we would want to see that before concluding the encoder itself is at fault.
`````

**REPLACE:**

`````latex
Muscle activations, which earlier versions of this work reported as reconstructed near chance (median $R^2$ 0.004), are reconstructed moderately by the properly trained model (median $R^2$ $0.56 \pm 0.01$); the earlier gap came from under-training, not from the data-generating process. They remain the hardest channel group (positions 0.86, velocities 0.76, tip and reach 0.75--0.76), and they are the group on which the gated model gains ($0.60$) and the CRBM-style model loses most ($0.24$).
`````

## 37. Conclusion (whole paragraph)

**FIND:**

`````latex
RTVarianceGaussianRBM, with its per-feature learned variance and two-phase warmup schedule, avoids the degenerate solutions of the Bernoulli and fixed-variance alternatives and reconstructs joint kinematics well. However, muscle-activation channels remain a weak point (\S4). The RTDBN collapses the resulting temporal hidden states into fixed-length embeddings that cluster into 10 kinematically interpretable movement phases. Test-split silhouette score matches training silhouette to within 0.0005, and the embeddings sit on a low-dimensional manifold. Further, an ablation demonstrates that the recurrent connection measurably shapes the per-timestep representation without improving downstream clustering on this fully-observed task, which can be explained by the completeness of the per-frame mechanical state (\S4). Meanwhile, testing gated and CRBM-style alternatives to plain recurrence (\S3.6) gives mixed and clearly positive results respectively, and enhances a concrete prediction for where recurrence should matter more: partially-observed, real-sensor data. All code is released as open-source extensions of Learnergy and SIT-FUSE.
`````

**REPLACE:**

`````latex
RTVarianceGaussianRBM, with its per-feature learned variance, a validation-selected learning rate and a two-phase warmup schedule, reconstructs held-out reaching windows far better than Bernoulli or fixed-variance alternatives (median $R^2$ 0.61 versus 0.09 and 0.57; ten seeds), though far worse than PCA or plain autoencoders (median $R^2$ above 1.00). The RTDBN collapses the resulting temporal hidden states into fixed-length embeddings whose $k$-means clusters carry a reading in terms of distance to the target and closing rate and transfer to held-out episodes. In a controlled ten-seed ablation the recurrent connection improves neither reconstruction nor any probe on the reach data, also when velocity is hidden from the input. A synthetic control shows that the recurrence can encode frame order when its weights are trained at a larger learning rate, which reconstruction-based selection does not choose, so the null is a statement about reconstruction-selected training and this dataset. A gated recurrence helps only through added capacity, CRBM-style history conditioning hurts, and a CRBM with a dynamic visible bias is unstable. Silhouette score is anticorrelated with reconstruction quality across the models studied and should not be used alone to compare them. All code is released as open-source extensions of Learnergy and SIT-FUSE.
`````

## 38. Appendix A: implementation details

_Note: Selected-lr grids from experiments/signfix_rerun/probe/*._

**FIND:**

`````latex
Source code for the temporal model classes and the dataset class and training infrastructure will be released publicly upon acceptance.
`````

**REPLACE:**

`````latex
Source code for the temporal model classes and the dataset class and training infrastructure will be released publicly upon acceptance. The Gaussian free energy used in training is checked against brute-force enumeration of all hidden configurations in a regression test, and the $\mathbf{W}'=0$ and memory-off controls are tested to remain exactly memoryless. Runs are checkpointed per epoch and may resume from a checkpoint; seeds fix the split, initialization and $k$-means, but a resumed run does not restore the random-number state, so repeated runs of the same seed are statistically but not bit-wise identical. Hyperparameters were selected by validation reconstruction MSE on one seed (seed 42, a split different from seeds 1--10); the grids were learning rate $\in \{0.001, 0.003, \ldots, 100\}$ (screening for 10 epochs at coarse spacing, then 30 epochs at $\{0.1, 0.3, 1, 3\}$ for the variance-Gaussian family), $\mathbf{W}'$ learning-rate multiplier $\in \{0.01, 0.1, 1\}$, and, for the full CRBM, $\{0.003, 0.01, 0.03, 0.1, 0.3, 1, 3\}$. The full CRBM at the selected rate $0.01$ diverged in 2 of 10 seeds; at $1.0$ it diverged in all ten.
`````

## 39. Appendix B figure caption

_Note: Use final_figures/supp_all_clusters.png (rename to fig3_supplement_all10clusters.png)._

**FIND:**

`````latex
Reach-error magnitude by $k$-means cluster, all 10 clusters (10 example windows per cluster, thin lines; mean, bold line).
`````

**REPLACE:**

`````latex
Reach-error magnitude by $k$-means cluster, all 10 clusters (seed 1; 8 example windows per cluster, thin lines; mean, bold line).
`````

## 40. Appendix B: table caption and body (rows)

_Note: Seed-1 clustering; same column definitions as before (window-mean reach-error norm, end-minus-start trend, window-mean joint-speed norm, window-mean muscle-activation norm, tip displacement end vs start)._

**FIND:**

`````latex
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
`````

**REPLACE:**

`````latex
0 & 2{,}174 & 0.143 & $-$0.077 & 0.069 & 1.535 & 0.164 \\
1 & 1{,}194 & 0.142 & $-$0.032 & 0.071 & 1.502 & 0.172 \\
2 & 1{,}207 & 0.577 & $-$0.122 & 0.082 & 1.555 & 0.224 \\
3 & 700 & 0.496 & $-$0.157 & 0.084 & 1.666 & 0.328 \\
4 & 713 & 0.226 & $+$0.004 & 0.076 & 1.500 & 0.202 \\
5 & 935 & 0.430 & $-$0.022 & 0.070 & 1.570 & 0.205 \\
6 & 706 & 0.488 & $-$0.028 & 0.066 & 1.525 & 0.132 \\
7 & 1{,}344 & 0.597 & $-$0.066 & 0.063 & 1.517 & 0.141 \\
8 & 877 & 0.652 & $-$0.167 & 0.090 & 1.512 & 0.265 \\
9 & 1{,}370 & 0.151 & $-$0.018 & 0.063 & 1.449 & 0.127 \\
`````


## ADDENDUM (2026-10-07): SIT-FUSE pipeline, Study C and Study D findings (additive; apply only if you want these in the paper)
Sources: notes/EXPLORATION_usefulness.md, RESULTS_downstream_probes.txt, RESULTS_imu_recurrence.txt, RESULTS_exploration_all.txt.
Suggested paragraph: "In the SIT-FUSE IIC pipeline, and in anomaly detection, imputation and generation, RTDBN did not outperform simple baselines (PCA, autoencoders, AR(5), Gaussian conditionals), and recurrence (W' trained vs W'=0) made no measurable difference on simulated reach (n=10 seeds). Under linear probes, trained learned-variance Gaussian RBM embeddings predict magnitude-type window statistics better than PCA/autoencoder embeddings (mean test R^2 0.684 vs 0.503 with full labels; 0.218 vs -0.153 with 10 labelled episodes; 0.647 vs 0.465 under test noise), while direction-type targets favour the baselines; nonlinear probes and hand-engineered features close this gap. On real IMU gait data, the full-learning-rate recurrent variant improved 3-class speed classification over its W'=0 ablation in a pre-registered replication (random-forest probe +0.062, linear +0.044), but not in the label-limited linear probe after correction (+0.016, Holm p=0.07); all splits share the same 57 subjects."
Do NOT claim recurrence or RTDBN is generally useful for clustering/anomaly/imputation/generation.
Git (run yourself; I never commit): git add notes experiments/signfix_rerun && git commit -m "Study C/D probes, exploration (anomaly/impute/generation/IMU), pre-registrations"


## ADDENDUM (2026-10-07, Study E): second IMU gait cohort (additive)
Source: notes/RESULTS_imu_cohort2.txt, PREREGISTRATION_imu_cohort2.md. On Bailey 2021 (14 subjects, 18 channels, 10 subject-level splits) the pre-registered recurrence hypothesis (canon_wp1 > W'=0 in all 3 probes) was NOT supported (differences +0.003 to +0.019, all CIs include 0). canon_wp1 beat PCA, MLP-AE and GRU-AE in the RandomForest probe (all Holm<=0.018) and beat PCA/MLP-AE in the linear all-labels probe, but not GRU-AE.
Suggested sentence: "On a second, independent gait cohort the recurrent-weight benefit seen in the first cohort did not replicate (W'=0 performed equivalently); we therefore attribute the RBM encoders' advantage on gait speed classification to the representation rather than to recurrence."
Do NOT claim recurrence helps on real gait data.
Git (run yourself; I never commit): git add notes experiments/signfix_rerun data/bailey2021_npy && git commit -m "Study E: second IMU cohort (Bailey 2021), pre-registered, recurrence not replicated"


## ADDENDUM (2026-10-07, code audit + Study F) (additive)
Sources: notes/AUDIT_rtrbm_construction.md, RESULTS_reach_fullrecurrence.txt, PREREGISTRATION_reach_fullrecurrence.md.
Suggested sentence (Sec on W'): "We verified the training gradient against exact maximum likelihood on enumerable models (agreement to machine precision for the surrogate with exact negatives; sampled CD-1 matches its exact expectation). The canonical setting (W' learning rate x0.01) has about 5% of the recurrent drive of the visible drive on gait data and is therefore close to W'=0; with W' trained at full rate (lr 0.3) the one-step prediction skill on reach rises by 0.18 (Holm p<1e-8) but order-sensitive probes do not improve significantly (reach trend +0.03, velocity change +0.02, both n.s.)."
Replace any wording that says the recurrent weights/implementation cannot use temporal order, and qualify "no benefit on reach" as applying to the canonical (weak-W') setting.
Git (run yourself; I never commit): git add notes experiments/audit experiments/signfix_rerun && git commit -m "Audit RTRBM construction (exact-ML gradient checks), Study F full-strength recurrence on reach"


## ADDENDUM (2026-10-08, Study G low-lr control) (additive)
Sources: notes/RESULTS_lowlr_control.txt, PREREGISTRATION_lowlr_control.md.
Suggested sentence: "Hidden units were largely saturated (80-85% of activations beyond [0.02, 0.98] for the recurrent model). Reducing the learning rate tenfold (0.3 to 0.03; validation reconstruction error within 2%) changed this only slightly (to 81%), because saturation is driven mainly by the learned visible variance; the gait conclusions were unchanged: no learning rate gave a significant benefit of the recurrent weights (Holm-adjusted p >= 0.21), and the recurrent model beat all four non-recurrent baselines in the random-forest probe at every learning rate."
Limitation to state: the control varies the learning rate only; it does not produce unsaturated codes (a variance floor/larger sigma initialisation was not tested).
Git (run yourself; I never commit): git add notes experiments/signfix_rerun && git commit -m "Study G: low learning-rate control on gait cohort 2"


## ADDENDUM (2026-10-11, Study H prediction objective) (additive)
Sources: notes/RESULTS_prediction_objective.txt, PREREGISTRATION_prediction_objective.md (Nick-approved scope, 2026-10-08).
Suggested paragraph: "To test whether the null result for recurrent weights reflects the reconstruction objective, we added a one-step-ahead prediction term to the training loss (weight 1) and compared a recurrent state with a state that carries only the previous frame (same objective, 10 seeds, pre-registered). The term raised one-step prediction skill from 0.095 to 0.501 (paired CI [+0.387,+0.424]), but the previous-frame-only model predicted better than the recurrent one (0.529 vs 0.501; difference -0.028, CI [-0.033,-0.023], Holm p<1e-5, 10/10 seeds), and the two did not differ on order-sensitive cluster probes (Holm p=0.88). Neither model reached the persistence baseline (0.614) at weight 1. Rewarding prediction therefore did not make the recurrent weights useful in this model."
Caveats to state: previous-frame-only prediction suffices on these data (Nick's anticipated caveat); prediction term lowers silhouette and reconstruction R2 (secondary); prediction head shares W,a,b with the generative model; BPTT/clip/saturation explanations for the recurrent deficit untested.
Git (run yourself; I never commit): git add notes experiments/signfix_rerun && git commit -m "Study H: prediction-objective 2x2 (recurrent vs previous-frame state)"
