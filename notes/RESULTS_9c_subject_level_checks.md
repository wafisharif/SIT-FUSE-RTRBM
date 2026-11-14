# Subject-level robustness of the replication verdicts H2 (S), H9 (P), H24 (13 new subjects AB15-AB30)

Not pre-registered as a separate batch: these are the subject-level analogues of the checks already done for H1, H3 and H21 (RESULTS_9_replication.md), run to see whether the split-paired verdicts survive resampling of the 13 subjects rather than the 10 splits. Code: experiments/camargo/cm_rep_subj.py, cm_rep_subj_report.py; output rep_subj_report.txt. Sanity: pooled numbers reproduce the earlier report exactly (speed R2 .765 / .235; H9 balanced accuracies .620/.561/.485/.579/.581; H24 gains .019 ... .031).

## H2, input S (encoder/baseline pairs fixed from the original splits)
- Speed (pooled R2, bootstrap over subjects): w0 .765 vs pca_win .235, d = +.529 [+.324, +.770]. Holds.
- Incline (per-subject within-direction Spearman rho, mean over subjects): canon .907 vs gru_ae .856, d = +.051 [+.017, +.090]; canon better in 9/13 subjects. Holds.
- Height (same statistic): w0 .812 vs gru_ae .794, d = +.018 [-.008, +.045]; w0 better in 8/13 subjects. DOES NOT hold at subject level. The split-paired verdict (d = +.111, Holm .001) overstated the evidence for height; note that the subject-level statistic is the mean of per-subject rhos, not the pooled rho, so the two are not identical quantities, but the conclusion for the paper is: height ordering is not robust to subject resampling.
Verdict: H2 on S is subject-robust for speed and incline, not for height.

## H9, input P (5% labels, RF; pooled balanced accuracy from per-subject confusion counts)
canon vs pca_frame +.059 [+.029, +.090]; pca_win +.135 [+.119, +.150]; mlp_ae +.041 [+.019, +.065]; gru_ae +.039 [+.017, +.060]. All four hold at subject level.

## H24 (canon_wp1 - w0, phase R2 by time step, subject-level bootstrap)
Gain rises from +.019 (t = 2) to +.030 (t = 29); Spearman rho between gain and t = +.867, subject-bootstrap CI [+.582, +.964]; gain at t = 29 [+.017, +.046]; at t = 2 [+.007, +.032]; the gain at t = 29 exceeds the gain at t = 2 in 13/13 subjects. Holds (and is a stronger monotonic trend than the split-level estimate of rho = +.554, because averaging across splits first removes noise).

## Take-away for the claims table
Only one replicated verdict weakens: H2 height on S. Everything else is subject-robust.
