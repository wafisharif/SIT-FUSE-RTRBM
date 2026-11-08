# Results 16: Nick's follow-ups (PREREGISTRATION_16)

Code: `experiments/camargo/cm_fu_ab.py` + `cm_fu_ab_report.py` (parts A, B; raw `fu_ab/`, `fu_ab_report.txt`, `fu_ab_verdicts.json`); `cm_speed.py` + `cm_speed_report.py` (part C; raw `speed_eval/`, models `runs/P_all/*_spd`, `speed_report.txt`, `speed_verdicts.json`). All paired over 10 splits. Gates for A/B passed (L=30 reproduces H21 to 3e-8 and table15 exactly; W'=0 feature identical for every L). Part C: 20/20 models trained; no held-out-speed window in training/validation/scaler (asserted in code); no divergent runs.

## A. Hidden-state reset / history length (new subjects; original in brackets)
Readout A (ridge trained on full history, test-time state reset to h0 L frames back). Gain in R^2 by L = 1, 2, 3, 5, 8, 12, 17, 23, 30: -0.043, +0.005, +0.014, +0.022, +0.027, +0.029, +0.030, +0.030, +0.030 [-0.033, +0.006, +0.011, +0.015, +0.019, +0.020, +0.020, +0.020, +0.020].
- A1 supported: Gain(30) - Gain(1) = +0.072 (CI +0.066, +0.079) [+0.053]. Resetting removes the advantage.
- A2 supported: mean Spearman(L, gain) = +0.99 [+0.96]. The advantage returns as history is restored, saturating at about 12-17 frames (0.2-0.3 s), consistent with the 10-20 frame memory of RESULTS_13.
- Caveat: at L = 1 readout A is below W'=0 (-0.043) because a reset state is out of the distribution the readout was trained on. Under readout B (retrained per L) the gain at L = 1 is about 0 (-0.001 new, +0.003 original), so with one frame of history the recurrent model carries no advantage; A3 supported on both cohorts. The literal reset (A) overstates the loss at very short L; B is the cleaner statement of "information in the last L frames".
- Spatial MAE reductions follow the same curve (+0.35 pp at L >= 17 on new subjects).

## B. Transition windows
Gain on transition windows: new +0.053 (CI +0.039, +0.067), original +0.039; positive in 10/10 splits. Steady gain: +0.030 / +0.020.
- B1 supported (Holm p .0001 new, .004 original).
- B2 supported: gain on transitions exceeds gain on steady windows by +0.023 (CI +0.011, +0.035) on new subjects; on original subjects +0.019 (CI +0.005, +0.034), Holm p .043 (borderline).
- Absolute performance drops a lot on transitions (R^2 0.67 vs 0.88 new; spatial MAE 7.4% vs 3.9% of cycle). By mode, new subjects: level +0.067 (8/10 splits; low absolute R^2 0.37), ramp +0.047, stair +0.056. The readout was trained on steady windows only; no transition-trained readout was tested.
- Window PCA was not evaluated on transitions (not pre-registered).

## C. Held-out speeds (treadmill >= 1.5 m/s removed from training; retrained)
New subjects, held-out fast (n = 6,956 windows): R^2 canon_wp1 0.928, w0 0.909, window PCA 0.956; spatial MAE 2.95% vs 3.20% (PCA 1.89%). In-distribution speeds (treadmill < 1.5): 0.895 vs 0.877 (PCA 0.936).
- C1 supported: gain on held-out speeds +0.020 (CI +0.012, +0.027), positive in 9/10 splits, Holm p .001. Original subjects: +0.023 (CI +0.011, +0.037), Holm p .022.
- C2 supported (non-inferiority): gain(fast) - gain(slow) = +0.001 (CI -0.004, +0.006) new; +0.007 (CI -0.001, +0.016) original; both lower bounds above -0.02.
- Window PCA again beats both RBMs. Held-out fast speeds are not harder than in-distribution speeds for these models (R^2 higher), probably because treadmill windows at high speed have large, clear joint excursions; this means the extrapolation is mild. The recurrence gain neither shrinks nor grows under it.
- Limits: only slow-to-fast extrapolation (pre-registered as the single design); the gain on held-out speeds (+0.020) is smaller than the headline +0.030 only because the treadmill subset differs (its in-distribution gain is +0.019).

## Document updates
None to earlier conclusions. RESULTS_15 and the earlier "literal reset test not done" entry in the meeting backup table are now superseded by part A.
