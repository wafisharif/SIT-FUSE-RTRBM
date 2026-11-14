# Exploration: where (if anywhere) are RTRBM/RTDBN embeddings useful for SIT-FUSE?

Status 2026-10-07. Every avenue now has >=10 seeds (nothing is preliminary). Discovery seeds 1-5 were used to explore; confirmatory seeds 6-15 (reach) and 11-20 (IMU) were analysed with pre-registered rules. The prediction objective is untouched (pending Nick). No model/hyperparameter was tuned after seeing results. Full tables: notes/RESULTS_exploration_all.txt (anomaly, imputation, generation), RESULTS_downstream_probes.txt (Study C), RESULTS_imu_recurrence.txt (Study D), explore/imu_summary*.txt.

## Correction to my earlier version
The first generation experiment (explore_generate.py) used a discriminator with within-sample CV on overlapping stride-1 windows and generated windows of length 20 vs real 30. It gave AUC 0.99 even for real-vs-real, so it was invalid. It is replaced by explore_generate2.py (train-real vs generated for fitting, held-out test-real vs fresh generated for scoring, all length 30, real-train "bootstrap" as floor). Only generate2 numbers are valid.

## Avenues (vs PCA / MLP-AE / GRU-AE / GRU-pred / AR(5) / Mahalanobis baselines, same split and scaling)
| Avenue | Seeds | Outcome for the RTRBM family |
|---|---|---|
| IIC clustering head on frozen embeddings | 10 x 9 inputs | Negative. Pre-registered rule not met. |
| Temporal-neighbour IIC pairing | 10 | Does not rescue; supervised ceiling NMI ~0.36-0.42 caps all encoders. |
| Anomaly detection (6 anomaly types, free energy / prediction / recon error) | 15 | Negative (below). |
| Imputation (channel / entry / block masks) | 15 | Negative (below). |
| Sequence generation (sample()) | 15 | Negative (below). |
| Magnitude/direction linear-probe battery (Study C, pre-registered) | 10 | Positive for magnitude targets, with caveats. |
| Nonlinear probes | 15 | Gap closes (RF on raw means beats RBM). |
| Real IMU speed classification (Study D, pre-registered replication) | 10 + 10 | Mixed: see below. |

### Anomaly detection (confirm seeds 6-15, AUROC; canon free energy `canon:fe`)
reverse 0.506, shuffle 0.513, splice 0.515 (chance), levelshift 0.963, noiseburst 0.944, dropout 0.617. Simple baselines are far better: AR(5) error 1.00/1.00/1.00 on reverse/shuffle/splice, difference-Mahalanobis 1.00 on shuffle/splice, pca_win 0.81/0.86/0.96, and ~1.00 on levelshift/noiseburst for every learned baseline. The RBM wins only on dropout against pca_win (0.617 vs 0.464, Holm p=3e-4) and loses to AR(5), Mahalanobis, GRU-AE and MLP-AE there (0.88-1.00). Discovery seeds agree.
### Imputation (RMSE, standardised units, lower better)
Channel masks: canon 0.815 vs pca_win 0.769, conditional-Gaussian 0.687 (both better, Holm p<1e-5); canon beats zero-fill 0.984, pca_frame 0.869, mlp_ae 0.929, gru_ae 0.922. Entry masks: canon 0.821 vs pca_win 0.634, linear interpolation 0.537, Gaussian 0.696 (all better). Block masks: canon 1.047 is worse than zero-fill 0.975.
### Generation (disc. AUC, 0.5 ideal; real-train floor 0.563)
canon, w0, wp1, iid Gaussian and AR(5) Gaussian all reach AUC 1.000: a random forest separates every generator from real windows. MMD^2: canon 0.627, w0 0.621, iid 0.642, AR(5) 0.602 (AR(5) significantly better, Holm p=0.0014). TSTR with canon samples is unstable (R^2 as low as -1800 on pos_range, one seed). Conclusion: sample() does not produce realistic windows and does not beat trivial Gaussian generators.

## Study C (confirmatory, n=10, notes/RESULTS_downstream_probes.txt)
Under ridge probes, canon vs best learned baseline on the 8 magnitude targets: full labels 0.684 vs 0.503; 10 labelled episodes 0.218 vs -0.153; test noise 0.647 vs 0.465 (pca_win). H-A accepted (12/12 Holm contrasts). canon vs w0 +0.003 (no recurrence effect); canon > bern +0.21; canon > gfix +0.05. Direction targets favour PCA/AE. Limits: hand-engineered |x| features reach 0.924; RF on raw window means beats canon (0.778 vs 0.733). Noise gaps vs pca_frame/mlp_ae/gru_ae are inflated by those encoders failing under noise; fair noise contrast is pca_win (+0.18).

## Study D (IMU, real data; pre-registered replication, notes/PREREGISTRATION_imu_recurrence.md, RESULTS_imu_recurrence.txt)
Origin: in exploratory seeds 1-10, canon_wp1 (W' trained at full lr) looked best on 3-class walking-speed accuracy. Replication on fresh split seeds 11-20 (10 seeds, unseen test subjects, chance 0.333):
| probe | canon_wp1 | w0 | canon | pca_win | mlp_ae | pca_frame | gru_ae |
|---|---|---|---|---|---|---|---|
| linear, all labels | 0.514 | 0.470 | 0.496 | 0.465 | 0.503 | 0.504 | 0.497 |
| linear, 3 subjects/class | 0.383 | 0.367 | 0.376 | 0.371 | 0.373 | 0.378 | 0.374 |
| RandomForest | 0.577 | 0.515 | 0.542 | 0.515 | 0.463 | 0.456 | 0.466 |
H-D1 (canon_wp1 > w0 in all 3 probes, Holm over 3): linear d=+0.044 (Holm p=0.022) holds, RF d=+0.062 (Holm p=1.2e-4) holds, 3-subjects/class d=+0.016 CI[+0.004,+0.032] but Holm p=0.071 FAILS. Under the pre-registered rule H-D1 is therefore NOT accepted in full. H-D2 (vs all four baselines): passes only for the RandomForest probe (+0.06 to +0.12, Holm p<6e-4); fails for both linear probes (the only linear Holm-significant contrast is vs pca_win; vs pca_frame/mlp_ae/gru_ae the CI includes 0). Seeds 1-10 show the same pattern (RF contrasts hold; linear ones do not survive Holm). Reach data: canon_wp1 is NOT better than canon/w0 (Study C).
Caveats: all splits draw from the same 57 subjects, so this tests split robustness, not new people; absolute accuracies are low (0.47-0.58 vs chance 0.33); the benefit is concentrated in the nonlinear probe and in the recurrent-strong variant, while the main recommended variant (canon, W' lr x0.01) shows only +0.027 over w0 (raw p=0.019, not corrected).
Reading: first evidence on real data that trained recurrence adds something, but it is modest, probe-dependent (RF/nonlinear), variant-dependent, and not corrected-significant in the label-limited linear probe. It is not strong enough to claim "recurrence is useful" without a second independent cohort.

## Study E (second independent gait cohort; pre-registered, notes/PREREGISTRATION_imu_cohort2.md, RESULTS_imu_cohort2.txt)
Cohort: Bailey 2021 (14 subjects, IMU-derived joint angles, 18 channels, slow/normal/fast), 10 subject-level splits (10 train/2 val/2 test), 7 encoders x 10 splits = 70 runs, RBM lr 0.3 chosen mechanically by validation MSE (Addendum B). Addendum C: pca_frame limited to 18 components (18 channels). Chance for 3 classes = 0.333.
| probe | canon_wp1 | w0 | canon | pca_frame | pca_win | mlp_ae | gru_ae |
|---|---|---|---|---|---|---|---|
| linear, all labels | 0.529 | 0.518 | 0.554 | 0.437 | 0.455 | 0.446 | 0.500 |
| linear, 3 subj/class | 0.404 | 0.401 | 0.391 | 0.379 | 0.382 | 0.381 | 0.405 |
| RandomForest | 0.610 | 0.591 | 0.602 | 0.413 | 0.559 | 0.498 | 0.479 |
H-E1 (canon_wp1 > w0, all 3 probes, Holm over 3): FAILS. d = +0.011 (CI -0.014..+0.036), +0.003 (CI -0.018..+0.026), +0.019 (CI -0.017..+0.060); Holm p = 1 in every probe. By the pre-registered rule, recurrence is NOT claimed across two cohorts.
H-E2 (canon_wp1 > each baseline, Holm over 4 per probe): RF passes against all four (d +0.05..+0.20, Holm <= 0.018). Linear all-labels beats pca_frame, pca_win, mlp_ae (Holm 0.013-0.033) but not gru_ae (d +0.029, Holm 0.275). Linear 3 subj/class: no baseline beaten after Holm. H-E2 fully holds only in RF.
H-E3 (canon vs w0, reported only): linear +0.036 (p=0.085), 3 subj/class -0.010, RF +0.011; none significant.
Caveats: only 14 subjects, so test sets are 2 subjects and splits overlap heavily (tests split robustness more than population generalisation); accuracies modest.
Reading: the RBM-family encoders beat frame-wise and window PCA and the MLP AE in the nonlinear probe in both cohorts, but the specific claim that trained recurrent weights (W') help is not replicated; w0 (no recurrence) is indistinguishable from canon_wp1. Combined with Study D (partial support, 2/3 probes on cohort 1) the honest statement is: no reliable evidence that recurrence adds value on gait; the RBM representation does.

## Study G: lower-learning-rate (less saturated) control, cohort 2 (pre-registered; notes/PREREGISTRATION_lowlr_control.md, RESULTS_lowlr_control.txt)
Motivation: 70-86% of hidden activations are saturated, so a reviewer could call the embeddings degenerate. Validation MSE is flat for lr 0.03-0.3 (<2%), so lr 0.03 and 0.1 are equally defensible. 40 new runs (canon_wp1, w0 x lr {0.03, 0.1} x splits 1-10); baselines reused.
G0 saturation: canon_wp1 0.805 / 0.829 / 0.853 and w0 0.590 / 0.591 / 0.710 at lr 0.03 / 0.1 / 0.3. Lowering lr 10x reduces saturation only slightly; it is driven mainly by the learned sigma (~0.33-0.39, so v/sigma^2 amplifies the drive ~8x), not by lr alone. So the control does NOT produce unsaturated embeddings; it shows the conclusions do not depend on lr.
G1 recurrence (canon_wp1 - w0): lr 0.03 lin +0.081, sub3 +0.022, rf +0.054 (unadjusted p 0.036/0.063/0.073, Holm over 6: 0.21/0.32/0.32); lr 0.1 lin -0.006, sub3 -0.004, rf +0.044 (Holm 1/1/0.32). No lr meets the claim rule. Observation (not a claim): canon_wp1 accuracy is stable across lr (lin 0.52/0.50/0.53; rf 0.63/0.63/0.61) while w0 is weaker at the lowest lr (lin 0.44/0.51/0.52), so the positive differences at lr 0.03 reflect an under-trained w0 more than a better canon_wp1.
G2 vs baselines: RF probe, canon_wp1 beats all four baselines at every lr (Holm <= 0.0023); linear all-labels beats pca_frame and mlp_ae but not gru_ae; 3-subjects/class: nothing after Holm. Same pattern as Study E.
Pre-registered conclusion rule satisfied: Study E conclusions are robust to the learning rate (no recurrence claim at either new lr; RF outcome identical).

## Study H: prediction objective, recurrent vs non-recurrent state (pre-registered, Nick-approved scope; notes/PREREGISTRATION_prediction_objective.md, RESULTS_prediction_objective.txt)
Design: 2x2 (recurrent state R / previous-frame-only state N) x (existing CD objective / + one-step prediction term, LAM=1), reach data, 10 seeds, lr 0.3, 40 runs, no divergences; sensitivity LAM in {0.1,10} on seeds 1-5 (20 runs). References on the same windows: persistence 0.614, AR(1) 0.697, AR(5) 0.702 (pred_skill).
Implementation checks passed: (i) no look-ahead (perturbing x[t:] leaves predictions at <=t unchanged), (ii) predict_seq equals an independent re-implementation (max diff 4e-7), (iii) R0 replicates Study F canon_wp1 (test MSE 778 vs 776, pred_skill 0.095 vs 0.092).
Cell means (pred_skill): R0 0.095, N0 0.153, R1 0.501, N1 0.529.
- H-H2 (objective works): R1-R0 = +0.406, CI [+0.387,+0.424], Holm 5e-11. Adding the prediction term raises one-step skill about 5x.
- H-H1 (PRIMARY, recurrence helps under the same objective): R1-N1 = -0.028, CI [-0.033,-0.023], Holm 3e-6. NOT SUPPORTED, and the effect is significant in the OPPOSITE direction: the previous-frame-only model predicts better (R1<N1 in 10/10 seeds; R0<N0 in 9/10). Sensitivity (seeds 1-5): R<N in 5/5 seeds at LAM 0.1, 1 and 10, and 4/5 at LAM 0.
- H-H3 (interaction): +0.030, Holm 0.007, but this only means the recurrent DISADVANTAGE shrinks under the objective (R0-N0 = -0.058 -> R1-N1 = -0.028); recurrence still never wins.
- H-H4 (clustering, order-sensitive probes reach_trend, vel_change): R1-N1 = +0.012 / +0.009, Holm 0.88: no difference.
- Nick's caveat is confirmed: next-frame prediction here is achievable from the previous frame; history beyond one frame does not help this model class.
- No forecaster claim: best RBM pred_skill is far below persistence at LAM=1 (R1 0.501, N1 0.529; paired difference to persistence -0.113 / -0.085). At LAM=10, N reaches 0.615 (seeds 1-5), about equal to persistence (0.614) and still below AR(1) (0.697). R at LAM=10: 0.568.
- Cost to clustering (secondary, not in a pre-registered family): the prediction term lowers tv_sil (0.168 -> 0.135 for R), reconstruction r2_median (0.581 -> 0.547), and the speed probe (R: 0.85 -> 0.50 R2 on seeds 1-5; N: 0.44 -> 0.38); more weight (LAM=10) lowers tv_sil to ~0.10. Test MSE improves (778 -> 658) because the prediction term also shapes W.
Untested explanations for R < N (do not assert): BPTT through 20 steps with gradient clip 1.0 and ~80% saturated hidden units may make the recurrent state a noisier predictor input; the 1-frame state is a clean function of v_{t-1}. A separate readout head, a smaller W' lr, or truncated BPTT might change this; none were tried (no tuning after results).
Takeaway for the paper: the reconstruction-objective null for W' is NOT an artifact of the objective; rewarding prediction does not make recurrence useful in this RTRBM on reach data. This is a negative result, reported as such.

## Code audit and Study F (2026-10-07; notes/AUDIT_rtrbm_construction.md, RESULTS_reach_fullrecurrence.txt)
The RTRBM / RTVarianceGaussianRBM gradients, BPTT and RTDBN stacking were verified exactly against enumerated maximum likelihood on tiny models; no bug found. The synthetic order task is passed (direction 1.000) at lr 0.3 with full-strength W'. The canonical arm (W' lr x0.01) has ~5% recurrent drive, so canon vs W'=0 was never a real recurrence test; hyper-parameters were chosen by reconstruction MSE, which is blind to recurrence. Study F (reach, canon_wp1 vs w0, both lr 0.3, 10 seeds; pre-registered): one-step prediction skill +0.184 (Holm 6e-9) but reach_trend and vel_change not significant => PARTIAL; reconstruction and silhouette slightly worse. Updated reading: recurrence is learnable and used, but gives no reliable downstream benefit.

## Honest conclusion
1. Recurrence: no effect on simulated reach (every contrast); on real IMU gait a modest, nonlinear-probe-dependent benefit in cohort 1 (Study D, 2/3 probes after Holm) that did NOT replicate in the independent cohort 2 (Study E, H-E1 fails in all probes). No reliable evidence that recurrence helps.
2. RTDBN is NOT useful in the SIT-FUSE IIC pipeline, anomaly detection, imputation, or generation; simple linear baselines win.
3. Confirmed positive: under linear probes, trained RBM hidden units encode magnitude-type statistics better than PCA/AE embeddings (label-efficient, noise-robust), closed by nonlinear probes and hand-engineered features.

## Lit review: why the negatives (verify before citing)
- Melchior et al. 2017 (arXiv 1401.5900), Cho et al., "Gaussian-Bernoulli RBMs Without Tears" (arXiv 2210.10318), Theis et al. 2011: GRBMs are hard to train and model continuous data poorly (explains weak generation/MMD).
- RTRBM (Sutskever 2008), RNN-RBM (Boulanger-Lewandowski 2012, arXiv 1206.6392): gains reported for density estimation of high-dim binary multimodal sequences, with RNN state separate from RBM units.
- Zeng et al. 2023 (arXiv 2205.13504): linear models are hard to beat on temporal tasks, consistent with AR(5)/PCA winning anomaly and imputation.
- IIC (Ji 2019, arXiv 1807.06653) needs semantically paired views; DynaCL (arXiv 2212.14366) uses temporal neighbours.

## Open items for Wafi/Nick
- Prediction objective (email sent; untouched).
- Study D was followed by Study E (second cohort): recurrence NOT replicated. Remaining: a larger cohort; a pre-registered test of the canon (W' x0.01) variant on IMU.
- Likelihood/density evaluation on binarised data where RTRBM is known to help; RNN-RBM-style separate recurrent state.
- BPTT vs layer-wise training (still undecided).
