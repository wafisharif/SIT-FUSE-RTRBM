# Results: dose-response of the recurrence gain to velocity information (PREREGISTRATION_12)

Code: experiments/camargo/cm_vel.py (input conditions), cm_split.py (V* inputs), cm_queue.py (stage `vel`), cm_vel_eval.py, cm_vel_report.py; raw vel_eval/*.json; report vel_report.txt; verdicts vel_verdicts.json. 60 new models (canon_wp1, w0 x V7, V14, V14s x 10 splits), none diverged; learning rate 0.3 unchanged. P values recomputed with the same evaluation code from the existing models. Sanity: the velocity channel equals the within-window first difference of the standardised angle (correlation 1.000); training-window velocity channels have mean 0 / std 1; shuffled velocity has per-window mean correlation -0.001 with the true velocity.

## Results (13 new subjects, 10 splits, phase R^2 at t = 29)
| condition | canon_wp1 | w0 | gain (canon_wp1 - w0) |
| P (no velocity) | .8756 | .8459 | +.0296 [+.020, +.040] |
| V7 (7 sagittal velocities) | .9211 | .9268 | -.0057 [-.009, -.003] |
| V14 (all 14 velocities) | .9246 | .9229 | +.0017 [-.003, +.007] |
| V14s (14 shuffled velocities) | .8669 | .8511 | +.0158 [+.009, +.022] |

## Pre-registered hypotheses (alpha .0125)
- D1 g(P) > g(V14): SUPPORTED (+.028 [+.018, +.038], p = .0006).
- D2 g(P) > g(V7): SUPPORTED (+.035 [+.025, +.048], p = .0003).
- D3 g(V7) > g(V14): NOT SUPPORTED (-.007 [-.014, -.001], p = .065): no further decline from 7 to 14 channels; the gain was already gone at 7 (it is even slightly negative there).
- D4 g(V14s) > g(V14): SUPPORTED (+.014 [+.008, +.019], p = .001): same-size uninformative channels do not remove the gain.
The secondary evaluation on the original test subjects agrees (D1, D2, D4 pass; D3 p = .042, wrong direction).

## Mechanism check (reported)
The velocity-free model w0 improves from .846 to .927 (V7) and .923 (V14), +.08 [+.07, +.09], i.e. it obtains from the input the information that the recurrent model otherwise obtains from its own history. Shuffled velocity does not help w0 (.851; secondary: +.005 [-.002, +.013] over P). canon_wp1 also improves (.876 -> .921/.925), but by less, so the gain disappears.
Mode accuracy (RF): w0 improves with velocity (.659 -> .724 V7, .716 V14), canon_wp1 less so (.692, .701).

## Verdict under the interpretation rule fixed in advance
The rule required D1, D3 and D4 all supported (plus w0 rising). D3 fails, so the strict statement "velocity substitutes for recurrence in a graded, monotone way" is NOT established by this batch. What is established: (a) giving the model velocity removes the recurrence gain (D1, D2); (b) this is due to the information in the channels, not the added input dimension (D4); (c) w0 gains what recurrence loses. D3 failed because the chosen intermediate dose (7 channels) already saturates the effect, so this design contains no condition where the gain is partially reduced. A finer dose gradient is needed to test monotonicity (see PREREGISTRATION_12b).
