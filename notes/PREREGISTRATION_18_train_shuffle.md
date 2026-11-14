# Pre-registration 18: does the cohort-1 recurrence gain need frame order during TRAINING?

Written 2026-11-10, before any run of this study exists. Follows PREREGISTRATION_17 R5, which showed that the trained cohort-1 RTRBM (W' x1, lr 0.1) does not use frame order at TEST time (shuffling test frames: RF 0.577 -> 0.573) while it beats W'=0 by +0.061 (RF, subject level). Open question: was the gain produced by W' learning from ordered windows during training?

## Design
- Cohort 1 (data/imu_full), the paper's reported splits 11-20, the paper's model and settings exactly (`canon_wp1`: RTVarianceGaussianRBM, W' lr multiplier 1, lr 0.1, 64 hidden, 30 epochs, sigma frozen 15, batch 32, clip 1.0, sampled negative particle).
- Only change: every TRAINING window has its 30 frames permuted, independently per window, with a fixed permutation (`np.random.RandomState(30000 + seed)`), applied once before training. Validation windows (monitoring only), and all windows used for embeddings and probes (train and test), stay in their original order. Output: `experiments/tmlr_review/runs/c1/canon_wp1_s{seed}_ftshuf/`.
- Probes, labels, caches and subject-level inference exactly as in rv_gait_cache.py / rv_gait_analysis.py (logistic regression C=1; RF 40 trees random_state 0 on every 4th training window; subject bootstrap 10,000; sign-flip permutation 100,000; seed 0).
- Cohort 2 is not run: it shows no recurrence gain to explain (+0.004 RF).

## Hypotheses and decision rule (fixed now)
- Primary P1 (RF) and P2 (linear): ordered-trained RTRBM minus frame-shuffle-trained RTRBM, subject level, Holm over the two probes.
- "The cohort-1 gain depends on frame order seen during training" is supported if P1 is positive with Holm p < 0.05. P2 is reported with the same rule. Otherwise: not supported (and if the shuffle-trained model stays above W'=0, the gain is attributed to W' acting as a non-temporal component).
- Secondary (descriptive, no Holm): shuffle-trained minus W'=0 (RF, linear); share of the ordered-vs-W'=0 gain that is removed, (ordered - shuffled) / (ordered - W'=0); val/test reconstruction MSE of the three models.

## Gates
1. With the frame shuffle OFF, the modified script reproduces the stored epoch-1 validation MSE of `canon_wp1` split 11 bit for bit (normal path unchanged).
2. The shuffle is a true within-window permutation: for every training window the sorted frames equal the original sorted frames, labels/subjects are untouched, and at least 99% of windows are actually reordered.
3. Every run finishes 30 epochs without divergence; a diverged run is reported and its split dropped from the paired contrasts.
No analysis choice will be changed after seeing results; a negative result is reported as negative.
