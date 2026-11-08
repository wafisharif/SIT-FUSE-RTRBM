# Pre-registration 15: recurrence gain by subject and seed, with wrapped phase error (descriptive)

Written 2026-11-08, before any per-subject or wrapped-error number for the new subjects was computed. Prompted by Nick's request (Nov 5): absolute scores and paired improvements by subject and seed, confirmation that the no-recurrence model was retrained, and wrapped phase error. No new hypothesis test is introduced; this is a descriptive table. The H21 statistic is unchanged.

## Protocol (identical to H21 / its replication; frozen models, nothing retrained or retuned)
- Models: `canon_wp1` (recurrent weights W' trained, learning-rate multiplier 1) and `w0` (W' initialised at zero and excluded from training for all 30 epochs: `W_prime.zero_()` and `requires_grad_(False)` in `cm_run.run_job`). Both were trained from scratch per split seed with the same data order and initial RNG seed. The comparison is therefore between retrained models, not an inference-time zeroing.
- Feature: hidden probabilities at the last (30th) frame of each window. Readout: standardised ridge, alpha 1.0, fitted on every second steady non-transition valid-phase window of the split's training subjects. Test windows: steady, non-transition, valid-phase windows of (a) the split's two original test subjects, (b) the 13 new subjects AB15-AB30 (10 splits each).
- Per (cohort, seed, subject, model): number of windows; R^2 within the subject (mean over the sin and cos targets of 1 - SSE/SST, SST about the subject's own mean); mean and median absolute wrapped phase error in degrees (angle from atan2 of the predicted sin, cos; error wrapped to [-180, 180]) and as percent of the gait cycle (degrees / 3.6).
- Gain = canon_wp1 minus w0 for R^2; w0 minus canon_wp1 for wrapped error (positive always means recurrence helps).

## Reproduction gate (must pass before any new number is reported)
1. Original cohort: per-seed pooled R^2 and mean wrapped error (degrees) of both models equal `h21.json` (`all_r2`, `all_mae`) to 1e-6.
2. New cohort: per-subject SSE of both models equals `rep_h21subj.json` to a relative 1e-6 (same data, same code path).
If either fails, the code is wrong and the study stops until the discrepancy is explained.

## Reported
- The full subject x seed table for both cohorts (R^2 and wrapped error for both models, and gains).
- Cohort summaries: mean per-seed pooled values; mean gain with 95% intervals from a two-way cluster bootstrap (resampling subjects and seeds); the number of subject-seed pairs and subjects with positive gain; per-subject gain averaged over seeds; spread of the gain attributable to seeds versus subjects (SD of seed means, SD of subject means).
- No p-value is used for a verdict. The H21 verdicts (supported; replicated) stand as written.

## Note added 2026-11-08 after the first run (reproduction gate, before any result was interpreted)
The first run failed gate 2 at the stated 1e-6 relative tolerance (largest relative difference 2.4e-6, 13% of subject-model cells above 1e-6). Cause, checked on the worst cell (seed 2, w0, AB27): my SSE summed float32 residuals column by column, which is only accurate to about 2e-6; the earlier script (`cm_rep_h21subj.py`) summed them flat, which agrees with a float64 reference to 2e-9. The predictions are identical. The per-subject statistics are now computed with float64 accumulation and all ten seeds were rerun; the gate is evaluated again on those outputs with the same tolerances. No other change.

## Addendum A (2026-11-08): metrics aligned with the paper Nick pointed to (Tang, Shushtari, Arami 2024, Sensors 24:2390, PMC11054798), written before the added numbers were computed
That paper (Section 2.6) measures gait phase accuracy with (i) the signed angle between the predicted and true (sin, cos) vectors, Δφ = atan2(ŷ2·y1 − ŷ1·y2, ŷ1·y1 + ŷ2·y2) / 2π, giving "spatial" error as a fraction of the cycle; spatial RMSE = sqrt(mean Δφ^2) and spatial MAE = mean |Δφ|, both reported in percent of the cycle; (ii) a temporal error at heel strikes (time between estimated and true heel strike, divided by the previous stride duration); and (iii) paired Wilcoxon signed-rank tests with Bonferroni correction, plus leave-one-subject-out and leave-one-condition-out evaluation. Our "mean absolute wrapped error" is identical to their spatial MAE (the angle between the vectors does not depend on their norms) once expressed in percent of the cycle (degrees / 3.6).
Added to this table, with no other change: spatial RMSE (percent of cycle) per cell and pooled, and a two-sided Wilcoxon signed-rank test of the recurrent-minus-W'=0 difference in (a) pooled per-seed R^2, spatial MAE and spatial RMSE (n = 10 seeds per cohort) and (b) per-subject means over seeds (n = 13 new, 7 original subjects). These tests are descriptive and reported unadjusted (3 metrics x 2 levels per cohort; Bonferroni-adjusted values also shown). The temporal (heel-strike) error and leave-one-condition-out evaluation are not part of this table; they are separate follow-ups (the latter is Nick's held-out speeds/conditions suggestion).
