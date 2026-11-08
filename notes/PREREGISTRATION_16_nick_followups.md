# Pre-registration 16: Nick's follow-ups (hidden-state reset, transitions, held-out speeds)

Written 2026-11-08, before any of the three analyses below was run. Source: Nick LaHaye's email of Nov 5, 2026: (a) "whether resetting the hidden state removes [the advantage]", (b) locomotion transitions, (c) held-out speeds/conditions. Everything below compares `canon_wp1` (recurrent weights W' trained) with `w0` (W' zero and frozen, retrained from scratch) under the same protocol as H21: phase target (sin, cos) of the left-leg gait cycle at the window's last frame, ridge readout (alpha 1) on the last-step hidden probabilities, R^2 averaged over sin and cos, and spatial MAE (mean wrapped error in percent of the cycle). Two test groups throughout: the original test subjects (2 per split, drawn from AB06-AB14) and the 13 new subjects (AB15-AB30). Ten splits (seeds). Primary evaluation is the 13 new subjects, as for every replication. All tests are paired over the 10 splits, using the existing `cm_analyze.contrast` (mean difference, bootstrap CI, t-test p); alpha .05 per family after Holm where the family has more than one test.

## A. Hidden-state reset / history length (frozen models, `runs/P_all`)
Feature at the last frame computed from only the last L frames of the 30-frame window, the hidden state being reset to the model's learned initial state h0 before those L frames (L = 30 is the standard H21 feature and must reproduce it). L in {1, 2, 3, 5, 8, 12, 17, 23, 30}. `w0` has no recurrence, so its feature must not depend on L (a check: maximum difference below 1e-5).
- Readout A (primary, the literal reset): the ridge is trained on L = 30 features of the training windows and applied to the test windows' L-frame features, so only the test-time state is reset.
- Readout B (secondary): the ridge is retrained at each L on L-frame features of the training windows (how much phase information the last L frames carry).
- Gain(L) = R^2(canon_wp1, L) - R^2(w0, L).
- A1. Resetting removes the advantage: Gain_A(30) - Gain_A(1) > 0 (one test, new subjects). Reported with Gain_A(1) itself.
- A2. The advantage returns as history is restored: mean over splits of the Spearman correlation between L and Gain_A(L) > 0 (one-sample t on per-split correlations).
- A3 (secondary, readout B): same two statements under readout B.
Reported: the whole curve, spatial MAE, both groups. A1 and A2 form the family (alpha .025 each).

## B. Transition windows (frozen models)
Windows flagged `trans` (the 30-frame window contains a label that is a transition between locomotion modes, e.g. level to ramp), non-static, non-artifact, valid phase (14,045 windows from AB06-AB14, 20,473 from AB15-AB30; no mode 0 windows are transitions). The readout is the H21 readout (trained on steady training windows), applied to transition windows. Steady test windows of the same subjects serve as reference.
- B1. The recurrence gain on transition windows is positive (new subjects, paired over splits).
- B2. The gain on transition windows differs from the gain on steady windows (two-sided; new subjects).
Reported: R^2 and spatial MAE of both models on transition and steady windows, by transition mode (level, ramp, stair), both groups. B1 and B2 form the family (alpha .025 each).

## C. Held-out speeds (retraining required)
Speed is controlled only on the treadmill, where each trial has a constant belt speed. Held-out speed band: treadmill belt speed >= 1.5 m/s (5,389 steady valid-phase windows in AB06-AB14, 6,956 in AB15-AB30). Training: for each split, `canon_wp1` and `w0` are retrained from scratch on the split's training subjects with every treadmill window of speed >= 1.5 removed (the scaler, the validation set and the capped sampling follow the same rule; everything else in the training protocol is unchanged: P input, 64 hidden units, learning rate 0.3, 30 epochs, W' multiplier 1). Readout: ridge on steady valid-phase training-subject windows excluding treadmill windows with speed >= 1.5 (every second window). Test: steady valid-phase treadmill windows with speed >= 1.5 of (a) the split's test subjects, (b) the 13 new subjects (the new subjects' windows are scored by the models of each split, with that split's scaler). Reference: steady treadmill windows with speed < 1.5 of the same test subjects (in-distribution speeds). Reference baseline: window PCA fitted on the same restricted training windows with the same readout.
- C1. On held-out speeds the recurrence gain is positive (new subjects).
- C2. The gain on held-out speeds is not smaller than on in-distribution speeds by more than 0.02 (non-inferiority; lower CI bound of held-out minus in-distribution above -0.02).
Reported: R^2 and spatial MAE of all three models for held-out and in-distribution speeds, both groups. C1 and C2 form the family (alpha .025 each). If a split diverges during training it is reported and the paired statistics use the remaining splits.

## Decision rules and caveats fixed in advance
- Slow-to-fast extrapolation was chosen as the single held-out design before looking at any result; a held-out middle band is not run.
- Self-selected level-ground speeds (slow/normal/fast) are not held out because the actual speed is not recorded for them; they stay in training.
- The new subjects were used in earlier follow-ups, so they are clean for this protocol only in that no model here was selected on them.
- No threshold, band edge or L grid will be changed after seeing results. Negative results are reported as negative.
