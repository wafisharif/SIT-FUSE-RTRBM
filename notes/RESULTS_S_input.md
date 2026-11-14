# Results: input set S (joints + IMU, 38 channels), pre-registered second input set

Protocol: notes/PREREGISTRATION_camargo.md (set S was declared from the start; both sets to be reported). AB06-AB14, T=30, 10 splits, 8 models, all hyperparameters as for set P (no retuning). Code: cm_queue.py S_all, cm_metrics.py S, cm_report.py S.

## H1 (4-way mode): SUPPORTED on S (RF and linear)
Balanced accuracy: RF canon .704, canon_wp1 .690, w0 .676, statfeat .710, pca_frame .611, pca_win .552, mlp_ae .607, gru_ae .608. Linear: canon .763, statfeat .748, others <= .744 (learned baselines .66-.68).
Canon beats all four learned baselines under RF with Holm p <= .0043 (+.094 to +.152) and under the linear probe with Holm p <= .0024 (+.083 to +.102). The gap to the autoencoders (about +.09) is larger than on set P (+.03 to +.04). Canon is statistically tied with summary statistics (RF -.005, p .69; linear +.014, p .12): with IMU channels the RBM matches the hand-built baseline rather than trailing it.

## H2 (graded condition): SUPPORTED on S
Best RBM per target vs best learned baseline, Holm over 3 targets:
- speed R2: w0 .846 vs pca_win .536 (diff +.31, p .0005, Holm .0015)
- incline (within-direction rho): canon .883 vs gru_ae .845 (+.038, p .0073, Holm .0073)
- stair height (within-direction rho): w0 .753 vs gru_ae .623 (+.131, p .0011, Holm .0022)
Caveats: the best RBM on speed and height is w0, the no-recurrence control, so the effect belongs to the RBM encoder family, not to recurrence. statfeat is higher on speed (R2 .896 vs .846) and ties on incline (.888) and height (.748).

## H4 (recurrence): NOT SUPPORTED on S (consistent with P)
canon_wp1 - w0: RF H1 +.014 (p .40), linear +.004 (p .82), transition detection -.007/-.009 (p .12/.11). Both input sets agree: no recurrence benefit.

## What this adds
Two-input-set summary for H1: supported on P (RF) and on S (RF and linear). H2: not supported on P, supported on S. H4: not supported on either. The IMU channels help the RBM family more than the autoencoders (graded targets, mode classification), which is a defensible claim: "RBM embeddings integrate heterogeneous kinematic and inertial channels better than PCA and autoencoders of the same size". Statistics baseline remains competitive.

## H3 (free-energy novelty detection) on S: SUPPORTED, and stronger than on P
Encoders trained on treadmill + levelground only (runs/S_lt, 10 splits), AUROC levelground vs ramp+stair on test subjects (code: cm_h3.py S; raw h3_auroc_S.json).

| fe | pe | re | pca_win | mlp_ae | gru_ae | ar5 | mahal_frame | mahal_diff |
|---|---|---|---|---|---|---|---|---|
| .805 | .631 | .689 | .683 | .758 | .750 | .544 | .789 | .545 |

Pre-registered rule (fe beats AR(5), difference-Mahalanobis, pca_win, Holm): met, Holm p < .0001 for all three (+.261, +.260, +.122).
Not part of the rule but informative: on S free energy also beats MLP-AE (+.048, p .0009), GRU-AE (+.055, p .0001) and frame-Mahalanobis (+.016, p .011), which it only tied on set P. These three extra contrasts are exploratory (not Holm-corrected, not pre-registered as requirements); they should be described as such. Dose-response (AUROC rises with incline and stair height index): rho = 1.0 for both for free energy (also high for AEs and frame-Mahalanobis).
Absolute AUROC is lower on S than on P (.805 vs .897) because the IMU channels add variation unrelated to terrain, but the RBM's relative standing improves.

## Two-input-set summary (all pre-registered, AB06-AB14)
| hypothesis | P (joints) | S (joints + IMU) |
|---|---|---|
| H1 mode classification | supported (RF) | supported (RF and linear) |
| H2 graded condition | not supported | supported |
| H3 free-energy novelty | supported | supported (and beats AEs, exploratory) |
| H4 recurrence | not supported | not supported |
Replication on new subjects (AB15-AB30) is still outstanding and is the remaining step before any of this is a firm claim.
