# Pre-registration: does recurrence help on real IMU gait data? (Study D; written BEFORE any seed 11-20 IMU result exists)
Date: 2026-10-06.

## Origin (exploratory, seeds 1-10 of the subject-split; post hoc, so NOT evidence by itself)
On the real IMU data (57 subjects x 3 walking speeds, unseen-subject test, 3-class speed), canon_wp1 (W' trained at full lr = strongest recurrent coupling) beat w0 (W'=0) and the learned baselines in the exploratory seeds: linear acc 0.529 vs w0 0.495 / pca_frame 0.509 / mlp_ae 0.506; RF acc 0.592 vs w0 0.523 / mlp_ae 0.472 / pca_frame 0.462. On the reach data canon_wp1 was NOT better than canon/w0 (Study C: canon - canon_wp1 +0.053 magnitude R2). This pattern was noticed only after the exploratory tables were produced, so it is tested here on fresh split seeds.

## Replication design
Split seeds 11-20 (subject-level 70/15/15, never analysed). Same code (imu_run.py), same settings as seeds 1-10: RBM lr 0.1 (chosen by validation MSE on seed 42 before any of this), 64 hidden units, 30 epochs, baselines at their round-2 settings. Encoders: canon_wp1, w0, canon, pca_frame, pca_win, mlp_ae, gru_ae. Probes: multinomial logistic regression (C=1) on standardised mean-pooled embeddings (full train labels), the same with 3 labelled subjects per speed class (5 draws), RandomForest (40 trees, every 4th train window). Metric: test accuracy on unseen subjects.
CAVEAT (stated now): all splits draw from the same 57 subjects, so seeds are not independent samples of subjects; this tests robustness to the split, not generalisation to new people. A claim from this study is therefore limited to "on this IMU cohort".

## Hypotheses (directional)
H-D1 (recurrence): canon_wp1 > w0 on accuracy in each of the three probes. Holm over the 3 probes; paired t over 10 seeds, bootstrap CI excludes 0.
H-D2 (vs baselines): canon_wp1 > each of pca_frame, pca_win, mlp_ae, gru_ae in each probe; Holm over 4 within each probe.
H-D3: canon vs w0 expected no difference (reported).
## Decision rule
Recurrence is claimed useful on real IMU data only if H-D1 holds in all three probes (Holm p<0.05, CI>0). A benefit over the baselines is claimed only for the probes/contrasts that pass H-D2. Anything failing is reported as failing. No retuning of lr, seeds, or probes after seeing seed 11-20 results. If H-D1 fails, the seed 1-10 pattern is reported as a non-replicated exploratory observation.
