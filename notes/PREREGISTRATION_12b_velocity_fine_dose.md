# Pre-registration 12b: finer dose gradient for the velocity manipulation (family of four)

Written 2026-11-04 after RESULTS_12 (the 7-channel dose already removes the gain, so monotonicity could not be tested) and before any model with fewer velocity channels was trained. This is a follow-up designed after seeing those results, stated as such.

## Conditions (same construction and training as PREREGISTRATION_12; nested subsets of the sagittal velocities)
- V1: velocity of knee_angle_l only (15 inputs).
- V3: velocities of hip_flexion_l, knee_angle_l, ankle_angle_l (17 inputs).
Existing conditions: P (0 channels), V7 (7), V14 (14). Models canon_wp1 and w0, 10 splits each (40 new models).

## Hypotheses (13 new subjects, paired over splits, alpha .0125 each; CI excluding 0 required)
Gain g(c) = phase R^2 (t = 29) of canon_wp1 minus w0.
- E1. g(P) > g(V1).
- E2. g(V1) > g(V3).
- E3. g(V3) > g(V7).
- E4. Across the four doses (0, 1, 3, 7 channels) the gain falls with the number of velocity channels: mean over splits of the Spearman correlation (doses vs g) is negative with bootstrap 95% CI excluding 0 (bootstrap over splits).
Reported: the gain at every dose with CI; w0 and canon_wp1 absolute R^2; secondary evaluation on the original test subjects. If E1 fails because the gain is already gone at V1, that is reported as "the effect saturates at one channel".
