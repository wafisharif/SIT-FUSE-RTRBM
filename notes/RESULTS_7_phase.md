# Results: gait-phase decoding (H21-H23)

Protocol: notes/PREREGISTRATION_7_phase.md (family of three, alpha = .05/3 = .0167, Holm within hypothesis). AB06-AB14, input P, T=30, 10 subject-level splits, saved models from runs/P_all, no new training. Code: experiments/camargo/cm_phase_prep.py (phase labels from gcLeft), cm_h21.py (embeddings + probes), cm_h21_report.py (statistics); raw output h21.json, h21_report.txt.

Addendum (sanity run): the code path was tested on split seed 1 before the other nine splits were run; seed-1 values seen: canon_wp1 last-step R2 .901 vs w0 .867, cross-mode .679 vs .132. All 10 splits (including seed 1) are in the results below.

Target: sin/cos of left-leg gait phase at the window's last frame, ridge probe, R2 averaged over the two components (test subjects). Included windows: steady, non-transition, valid cycle segmentation (about 7.8k training and 6.7k test windows per split).

## Mean test R2
| embedding | all modes | cross-mode (train level+treadmill, test ramp+stair) | circular MAE (deg), all modes |
|---|---|---|---|
| canon_wp1, last-step hidden | .913 | .619 | 11.6 |
| w0 (W' = 0), last-step hidden | .893 | .380 | 12.7 |
| canon, last-step hidden | .894 | .412 | 12.5 |
| canon_wp1, window-mean hidden | .897 | .222 | 11.8 |
| pca_win | .931 | .627 | 9.1 |
| mlp_ae | .874 | .626 | 12.9 |
| gru_ae | .875 | .579 | 12.8 |
| raw last frame (14 dims) | .877 | .541 | 12.0 |
| raw flattened window (420 dims) | .936 | .653 | 8.7 |

## H21: SUPPORTED. Recurrence helps decode gait phase
canon_wp1 minus w0 (last-step hidden): +.020 R2, 95 % CI [+.016, +.025], p = 2.3e-5. All ten splits are positive (+.008 to +.034). Circular error falls from 12.7 to 11.6 degrees. This is the first test in this project where the recurrent connection gives a measurable benefit. It is consistent with the earlier mechanism finding (H20): canon_wp1 is the variant that learns time order, and phase is the first target where time order matters, because the same posture occurs at two phases and only the direction of motion separates them.

Caveats, all from the same data: (1) the effect is small in R2 (.02); (2) it is a linear-readout effect: with a random-forest probe the canon_wp1 minus w0 gap shrinks to +.005 (range -.018 to +.029 across splits), so a nonlinear probe recovers most of the phase information from the frame-wise model's hidden state too; (3) the canonical model (canon, W' learning rate x0.01) shows no benefit (.894, same as w0), so the effect needs the variant with a fully trainable W'; (4) the window-mean readout (the one used in all earlier batches) shows much less (.897), so the benefit lives in the time-resolved state.

## H22: NOT SUPPORTED. The RBM's time-resolved code does not beat the baselines' window embeddings
Best RBM variant canon_wp1 beats the MLP autoencoder (+.039, Holm .001) and the GRU autoencoder (+.037, Holm .0098) but loses to window PCA (-.018 [-.026, -.011], Holm .006). Window PCA (and the raw window) simply encode the whole 0.5 s of posture, which contains the direction of motion, and a linear probe reads it well. The pre-registered rule needs all three contrasts, so H22 fails; the result is a significant deficit against window PCA, not a tie.

## H23: NOT SUPPORTED (pre-registered correction). Cross-terrain generalisation of the phase code
Trained on level ground and treadmill, tested on ramp and stair: canon_wp1 .619 vs w0 .380 (+.239 [+.122, +.387], raw p = .0089, Holm over four contrasts .036, above .0167). It does not differ from window PCA (-.008), the MLP autoencoder (-.007) or the GRU autoencoder (+.040). Large between-split variance. The direction is encouraging (recurrence carries phase better into unseen terrain) but it does not pass the stricter family threshold, so it is reported as a hypothesis for the replication, not as a finding.

## Take-aways
1. A first positive for recurrence: with a time-resolved readout and a freely trainable W', the RTRBM encodes gait phase better than its own frame-wise ablation, on all ten splits. Small, linear-probe-dependent, from the same nine subjects.
2. It is not better than simply doing PCA on the window, so the practical advantage over simple baselines is not shown.
3. Time-resolved readout matters: the window mean throws away what recurrence adds (cross-mode R2 .22 vs .62 for canon_wp1).
4. The sensible follow-up is a replication on AB15-AB30 (protocol in PREREGISTRATION_7_phase.md) and, if it holds, a model variant trained with a prediction-oriented objective, since reconstruction alone gives W' little to do.
