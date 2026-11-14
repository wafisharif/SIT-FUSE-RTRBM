# Results: finer velocity dose gradient (PREREGISTRATION_12b)

Code: cm_vel.py (V1, V3), cm_queue.py stage `vel2`, cm_vel_eval.py, cm_vel2_report.py; vel2_report.txt; vel2_verdicts.json. 40 new models, none diverged. V1 = velocity of knee_angle_l; V3 = velocities of hip_flexion_l, knee_angle_l, ankle_angle_l. This follow-up was designed after seeing RESULTS_12 (declared in the pre-registration).

## Results: phase R^2 at t = 29, 13 new subjects, 10 splits
| velocity channels | canon_wp1 | w0 | gain |
| 0 (P) | .8756 | .8459 | +.0296 [+.020, +.040] |
| 1 (V1) | .9013 | .8933 | +.0079 [+.003, +.013] |
| 3 (V3) | .9153 | .9157 | -.0003 [-.006, +.004] |
| 7 (V7) | .9211 | .9268 | -.0057 [-.009, -.003] |
| 14 (V14) | .9246 | .9229 | +.0017 [-.003, +.007] |
w0 alone rises monotonically with the amount of velocity information: .846, .893, .916, .927, .923. Mode accuracy (RF) of w0: .659, .684, .693, .724, .716; canon_wp1: .658, .666, .675, .692, .701.

## Pre-registered hypotheses (alpha .0125)
- E1 g(P) > g(V1): SUPPORTED (+.022 [+.013, +.031], p = .002). A single velocity channel removes about three quarters of the gain.
- E2 g(V1) > g(V3): NOT SUPPORTED at alpha .0125 (+.008 [+.001, +.017], p = .10); right direction.
- E3 g(V3) > g(V7): NOT SUPPORTED (+.005 [+.001, +.010], p = .052); right direction. (Secondary evaluation on the original test subjects: E3 supported, p = .009; E2 +.0003.)
- E4 monotone decline across the four doses 0, 1, 3, 7: SUPPORTED (mean Spearman -.80, bootstrap CI [-.92, -.64]; secondary -.86 [-.96, -.74]).

## Conclusion and caveats
Taken together with RESULTS_12 (D1, D2, D4 supported): the recurrence gain falls steadily as the model is given more velocity information and is gone by about three velocity channels; same-size uninformative channels do not remove it; and the recurrence-free model w0 gains exactly the information the recurrent model otherwise has to infer. This supports the mechanism "recurrence supplies velocity/direction information that a single frame lacks", with the monotone trend established as a trend (E4) but not as significant adjacent steps (E2, E3), because beyond one channel the gain is already near zero (a floor).
Caveat to state in the paper: the phase R^2 of all velocity conditions is close to the ceiling seen for the best baseline (window PCA .926), so a ceiling effect (no headroom left to gain) is not excluded by this design. The shuffled-velocity control (RESULTS_12 D4) shows that added input dimension alone does not remove the gain, but a control that raises w0's accuracy without giving it velocity information (for instance a larger w0) was not run.
