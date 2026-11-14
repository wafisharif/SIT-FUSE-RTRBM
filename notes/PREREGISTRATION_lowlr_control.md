# Pre-registration, Study G: lower-learning-rate (less saturated) control on gait cohort 2 (written 2026-10-07 BEFORE any run below)

## Why
Trained RBM hidden units are 70-86% saturated (<0.02 or >0.98) on gait data (audit, lr 0.3), i.e. near-binary codes. A reviewer can argue the embeddings are degenerate and the Study E conclusions are an artifact of an over-aggressive learning rate.
Validation reconstruction MSE (canon, split seed 42, Study E Addendum B) is flat for lr 0.03-0.3 (87.7, 88.2, 86.7; <2% apart) and much worse at 1.0 (155.7), so lr 0.03 and 0.1 are equally defensible by the pre-declared rule. lr 0.1 is also what cohort 1 (Study D) used.

## Design (fixed now)
Cohort 2 (Bailey 2021), splits 1-10 identical to Study E, encoders canon_wp1 and w0 (RBM, 64 hidden), lr in {0.03, 0.1}; everything else (30 epochs, sigma frozen 15, batch 32, clip 1.0, sampled negative, T=30 windows) unchanged. 40 new runs.
Baselines (pca_frame, pca_win, mlp_ae, gru_ae) are lr-independent and are reused unchanged from Study E. The Study E lr=0.3 results are the third point of the sweep. canon (W' x0.01) is not rerun (H-E3 was report-only).
Probes identical to Study E (analyze_cohort2.metrics): logistic all labels, logistic 3 subjects/class (5 draws), RandomForest (40 trees, every 4th window); label = walking speed class.

## Outcomes and decision rules
G0 (descriptive): fraction of per-timestep hidden activations saturated (<0.02 or >0.98) per model and lr, on a fixed common set of windows (first 12 sessions, non-overlapping T=30, global standardisation), seeds 1-10.
G1 (recurrence robustness): canon_wp1 - w0 in each of the 3 probes at each lr; paired t, bootstrap 95% CI; Holm over the 6 tests (2 lr x 3 probes). Recurrence is claimed at an lr only if all 3 of its probes have Holm<.05 and CI>0.
G2 (RBM vs baselines robustness): canon_wp1(lr) - each of the 4 baselines, per probe, Holm over 4 within each (lr, probe), as in H-E2.
G3 (exploratory, no test): across the 3 lr values, accuracy of canon_wp1 and saturation vs lr.
Conclusion rule: Study E conclusions are "robust to learning rate" iff (i) G1 claims recurrence at neither new lr, and (ii) the RF result of H-E2 (canon_wp1 beats all four baselines) has the same outcome (holds / fails) at both new lr. Otherwise the differences are reported and the Study E statement is qualified accordingly.
Failures/divergences are reported, never dropped. No retuning after seeing results.
