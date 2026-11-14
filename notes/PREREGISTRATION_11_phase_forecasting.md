# Pre-registration 11: phase forecasting (family of four)

Written 2026-11-04 before any forecasting target was computed. Frozen models only (no training): the canonical models already trained on the 10 splits (input P, all modes): canon_wp1, w0, canon, pca_win, mlp_ae, gru_ae.

## Question
Recurrence helps decode the CURRENT gait phase by about +.02 to +.03 R^2 (H21), where window PCA is already near .93. Forecasting the phase h frames after the window ends needs information about the stride rate carried by the history, so the benefit of recurrence should grow with the horizon.

## Target and data
- Phase is the left-leg gait-cycle percentage from gcLeft (as in H21/H24, cm_phase_prep.py). The target at horizon h is (sin, cos) of 2*pi*phase/100 at the 200 Hz sample corresponding to frame (k+1)*T - 1 + h of window k (T = 30, 60 Hz, sample = round(frame*10/3)).
- Horizons h in {0, 5, 10, 20, 40} frames (0, 83, 167, 333, 667 ms). h = 0 must reproduce the H21 targets exactly (checked in code before any result is read).
- Validity: the existing rule extended to the span from the window start to the forecast sample (no run of more than 3 zero-phase samples; sample index inside the trial). Window must be steady and not a transition (as H21).
- Common sample set: only windows valid for ALL horizons are used, so that every horizon is scored on the same windows. The number of windows is reported.
- Train windows: training subjects' valid windows, every second window (as H21); test: 13 new subjects AB15-AB30 (PRIMARY) and the original test subjects of each split (secondary).
- Representation: last-step hidden state for RBMs (as H21), window embedding for pca_win / mlp_ae / gru_ae. Probe: ridge (alpha 1) on standardised features to the (sin, cos) pair, R^2 averaged over the two components (cm_h24.r2_sc). No other probe is decision-bearing.
- Reference (not decision-bearing): ridge from the TRUE current (sin, cos) phase to the future (sin, cos) phase (shows how much of the target is a deterministic rotation of the current phase), and the same RF-free pipeline.

## Hypotheses (paired over the 10 splits, evaluated on the 13 new subjects, alpha = .0125 each, CI excluding 0 also required)
- F1. The recurrence gain (canon_wp1 - w0) is larger at h = 20 than at h = 0.
- F2. The recurrence gain at h = 20 is positive.
- F3. canon_wp1 forecasts better than pca_win at h = 20.
- F4. canon_wp1 forecasts better than gru_ae at h = 20.

## Reported, not decision-bearing
The gain curve over all five horizons; Spearman correlation of the mean gain with horizon; h = 40; canon, mlp_ae; the secondary evaluation on the original test subjects; the oracle reference.

## Rules
Horizons, windows, probe and hypotheses are fixed here. All four are reported whatever the outcome. A bug found after seeing results is fixed and re-run in full, with the change stated in an addendum.
