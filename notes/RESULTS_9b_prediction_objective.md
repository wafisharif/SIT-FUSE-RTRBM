# Results: prediction-oriented training objective (PREREGISTRATION_9) - NULL / NEGATIVE

Code: experiments/camargo/cm_pred.py (VPred), cm_queue.py stages `pilot_pred`, `pred`, cm_pred_eval.py, cm_pred_report.py. Raw: pred_eval/s1..s10.json, lam_choice.json, pred_report.txt, pred_verdicts.json. No deviation from the pre-registration; no split diverged (20/20 trained).

## Pilot (seed 11, input P, wp1_pred)
Final validation reconstruction MSE: lambda 0: 91.92, 0.3: 91.00, 1: 95.91, 3: 90.26, 10: 94.43, 30: 100.98 (limit 1.10 x 91.92 = 101.11). The mechanical rule therefore chose lambda = 30 (the largest value tested, passing by a margin of 0.13). Note for readers: the rule's constraint barely bound, so lambda = 30 is the edge of the searched grid, not an interior optimum; a larger grid was not run (not pre-registered).

## What the objective did
It did what it was designed to do mechanically: one-step-ahead prediction error pe on the new subjects fell from 8.15 (canon_wp1) to 4.42 (wp1_pred), reconstruction error was unchanged (2.65 -> 2.61), and the control w0_pred (W' = 0, same term) cannot use history (pe 16.4, like canon 16.1). So the recurrent pathway is used more for prediction.

## Pre-registered hypotheses (13 new subjects, 10 splits, alpha .0125): NONE SUPPORTED
- H25 wp1_pred > canon_wp1 on phase R2 (t = 29): .869 vs .876, d = -.007 [-.016, +.003], p = .21. Not supported (wrong sign).
- H26 wp1_pred > pca_win on phase R2: .869 vs .927, d = -.058 [-.066, -.050], p = 4e-7. Not supported (window PCA clearly better).
- H27 recurrence effect larger under the new objective: (wp1_pred - w0_pred) = +.016 vs (canon_wp1 - w0) = +.030, difference -.013 [-.034, +.004], p = .23. Not supported: the recurrence benefit is, if anything, smaller.
- H28 non-inferiority of RF mode accuracy: wp1_pred .636 vs canon_wp1 .658, d = -.022 [-.034, -.010]; lower bound -.034 < -.02. Not supported (accuracy got worse; linear probe -.012 [-.026, +.003]).

## Secondary (original test subjects), same direction
Phase R2: wp1_pred .902 vs canon_wp1 .913 (d = -.010 [-.016, -.004]), vs pca_win .931 (d = -.029). Recurrence gain +.008 vs +.020. RF mode accuracy .676 vs .695.

## Interpretation (stated as hypotheses, not findings)
Making the hidden state predictive of the next frame concentrates the code on what is needed to predict (smooth continuation of the current pose), which is already contained in the current frame, so the hidden state does not become more informative about phase. The extra term also competes with the contrastive-divergence objective at lambda = 30 (training MSE rises from 66 to 76 in the pilot), plausibly costing representational quality for the downstream probes. This is not tested here. Ideas not run: smaller lambda than the rule allows (the pilot was pre-specified with the 1.10 cap), multi-step prediction, a held-out-subject-aware choice of lambda.

## Consequence for the paper
Report as a pre-registered negative result: a prediction term improves one-step prediction substantially but does not improve phase decoding or mode classification and slightly harms them; the recurrence effect remains the modest +.02 to +.03 R2 seen with the canonical objective.
