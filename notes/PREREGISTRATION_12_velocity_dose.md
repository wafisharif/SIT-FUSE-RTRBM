# Pre-registration 12: dose-response of the recurrence gain to velocity information (family of four)

Written 2026-11-04 before any model with velocity channels was trained.

## Question
Earlier: the recurrence gain on phase decoding exists with joint angles only (P) and disappears when IMU channels (which contain angular velocity and acceleration) are added (S). Is the mechanism that recurrence supplies velocity (direction of motion) information the single frame lacks? If so, giving the model velocity directly should shrink the gain in proportion to how much velocity information it receives, and giving it uninformative extra channels of the same size should not.

## Manipulation (input conditions; all else unchanged: 30 epochs, sigma frozen 15, lr 0.3, batch 32, 64 hidden, grad clip 1, split seeds 1-10, all modes)
Per-window velocity: v_t = x_t - x_{t-1} within the window on the standardised joint angles (v_0 := v_1), then each velocity channel standardised with the mean/std of the TRAINING windows of that split (same statistics at test and for the new subjects). Appended to the 14 joint-angle channels:
- P: no velocity channels (existing models, 14 inputs).
- V7: velocities of the 7 sagittal-plane channels: pelvis_tilt, hip_flexion_r/l, knee_angle_r/l, ankle_angle_r/l (21 inputs).
- V14: velocities of all 14 channels (28 inputs).
- V14s (control): the same 14 velocity channels but each window's velocity block replaced by that of a different, randomly chosen window (permutation fixed by seed 777; new subjects: 778). Same marginal distribution and smoothness, no information about the window's own motion (28 inputs).
Models: canon_wp1 and w0 on each of V7, V14, V14s, 10 splits each (60 new models). The learning rate 0.3 chosen for P is kept (no re-tuning, to avoid a condition-specific advantage); a split that diverges is reported as diverged and excluded from that condition's paired tests with the number stated.

## Outcome
Gain g(c) = phase R^2 (last-step hidden state, ridge on sin/cos of the left-leg gait phase, protocol of H21) of canon_wp1 minus w0, in condition c, per split. Primary evaluation: 13 new subjects (AB15-AB30); secondary: original test subjects of each split. The P values are recomputed with the same code from the existing frozen models.

## Hypotheses (paired over splits, alpha = .0125 each, CI excluding 0 also required)
- D1. g(P) > g(V14): full velocity information removes part of the gain.
- D2. g(P) > g(V7).
- D3. g(V7) > g(V14): the effect is monotone in the amount of velocity information.
- D4. g(V14s) > g(V14): uninformative channels of the same size do NOT remove the gain (excludes a pure input-dimension explanation).

## Reported, not decision-bearing
g(V14) itself and its CI; absolute phase R^2 of canon_wp1 and w0 in every condition (the proposed mechanism predicts that w0 improves with velocity information while canon_wp1 does not); per-time-step gain curves; mode accuracy (RF) of the V conditions; training MSE, sigma, divergence counts; the secondary evaluation.

## Interpretation rule (fixed now)
"Velocity substitutes for recurrence" is claimed only if D1, D3 and D4 are all supported AND w0's phase R^2 rises with velocity information. If D4 fails, the drop is attributed to input dimension / optimisation rather than information. If D1 fails, the earlier S-vs-P difference is not explained by velocity information in this way.

## Rules
No change to conditions, hypotheses or learning rate after seeing any result. All four hypotheses reported.
