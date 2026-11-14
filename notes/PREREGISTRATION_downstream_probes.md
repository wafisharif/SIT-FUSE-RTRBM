# Pre-registration: what are RTRBM/RTDBN embeddings good for? (Study C; written BEFORE any confirmatory seed (6-15) was analysed)

Date written: 2026-10-06. Origin: an exploratory campaign on discovery seeds 1-5 (notes/EXPLORATION_usefulness.md) tried anomaly detection, imputation, generation, clustering, label-efficient probing, noise robustness, a 13-target probe battery, nonlinear probes and a real-IMU replication. Most avenues were negative for the RTRBM family. One pattern was positive and is tested here on seeds that were never used in the exploration. No part of this study changes models, hyperparameters, or the probe after seeing the confirmatory results.

## Claim under test
Under LINEAR probes on frozen 64-d mean-pooled embeddings, trained learned-variance Gaussian RTRBM embeddings (the corrected protocol) predict magnitude-type window statistics (energy-like quantities that a mean-pooled linear code cannot represent) much better than PCA / autoencoder / GRU-autoencoder embeddings do, with few labels, and remain accurate when test windows carry sensor noise. The claim is NOT that this is due to recurrence, and NOT that it holds against nonlinear probes or hand-engineered features (those are run as limits, below).

## Data and seeds
Reach data (data/reach_fixed_biased_100), the same split/scaling/windows code as all earlier studies. Confirmatory seeds 6-15 (ten seeds; seeds 6-10 already trained in round 1, seeds 11-15 trained fresh with the identical settings: canonical lr 1.0 with W' lr x0.01, W'=0, W' lr x1, fixed-variance Gaussian `gfix` lr 0.3, Bernoulli `bern` lr 0.1 on MinMax data; baselines at their round-2 settings). Seeds 1-5 (discovery) are excluded from every confirmatory test.

## Encoders
RTRBM variants: canon, w0 (W'=0), canon_wp1, gfix, bern. Learned baselines: pca_frame, pca_win, mlp_ae, gru_ae. Controls: rawmean (window mean of raw frames), rand_sig (random sigmoid features, mean pooled), rawabs (window mean of |x| and x^2; hand-engineered, expected to dominate magnitude targets because those targets are defined from |x| and x^2).

## Outcomes (fixed)
Probe: ridge (alpha=1) on train-standardised embeddings (as in all earlier probes). Magnitude family (8 targets): speed = mean|qvel|, kinetic = mean qvel^2, act_level = mean|act|, act_energy = mean act^2, jerk = mean|diff qvel|, pos_range = mean over joints of (max-min qpos), tip_speed = mean|diff tip|, reach_abs = mean|reach|. Direction family (5 targets, counter-family): phase, reach_trend, vel_signed, tip_disp, act_trend. Per encoder and seed the primary score is the mean test R^2 over the 8 magnitude targets in each of three conditions: (F) probe trained on all 70 training episodes; (L) probe trained on 10 random training episodes (mean of 5 draws); (N) the F-probe evaluated on test windows with added N(0, 0.5^2) noise (standardised units). Direction-family means are reported identically.

## Hypotheses (directional) and tests
H-A: canon > each of pca_frame, pca_win, mlp_ae, gru_ae on the magnitude mean, in each of F, L, N. Test: paired by seed (10 seeds), paired t / Wilcoxon / bootstrap CI, Holm over the 4 baseline contrasts within each condition. H-A is accepted only if all four contrasts pass in all three conditions (Holm p<0.05, CI excludes 0).
H-B (design choices): canon > bern and canon > gfix on the magnitude mean (F), Holm over 2. Expectation stated now: canon > bern; canon vs gfix is not expected to differ clearly.
H-C (recurrence): canon vs w0 and canon vs canon_wp1 on the magnitude mean. Expectation: no advantage for recurrence.
Counter-family: canon vs the four learned baselines on the direction mean. Expectation: baselines better (reported, not tested for superiority of canon).
Limits (reported descriptively, never used to rescue H-A): rawabs and rawmean vs canon in F/L/N; and a RandomForest probe (30 trees, min_samples_leaf 3, max_features 0.3; 2,500 random training windows or the 10-episode subset) on canon vs rawmean, pca_win and mlp_ae for speed, kinetic, pos_range, act_energy (10 seeds). Expectation stated now: under the nonlinear probe canon has no advantage over rawmean.

## Decision rule for what may be claimed in the paper
If H-A holds: "under linear probes RTRBM embeddings carry magnitude information that PCA/AE embeddings lack, noise-robustly and label-efficiently". Regardless of H-A, the paper must state that recurrence is not responsible (H-C), that nonlinear probes or hand-engineered features close the gap (Limits), and that direction-type targets favour the baselines. If H-A fails in any cell, the claim is dropped to the cells that hold and the failing cells are reported.
