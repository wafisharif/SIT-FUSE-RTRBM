# Results 15: recurrence gain by subject and seed, with wrapped phase error (PREREGISTRATION_15)

Code: `experiments/camargo/cm_table15.py`, `cm_table15_report.py`. Raw: `table15/s1..s10.json`; full report `experiments/camargo/table15_report.txt`; tables `table15_original_subjects.csv` (20 subject-seed cells) and `table15_new_subjects.csv` (130 cells), copied into `notes/`. Protocol = H21 (last-step hidden, ridge, steady non-transition windows), frozen models. `canon_wp1` = recurrent; `w0` = W' zeroed and excluded from training for all 30 epochs, trained from scratch per seed (retrained, not zeroed at inference; `cm_run.run_job`).

## Reproduction gate: passed
Original cohort vs `h21.json`: max |dR2| 3e-8, max |d mean wrapped error| 9.5e-7 deg. New cohort vs `rep_h21subj.json`: max relative SSE difference 1.1e-7. (The first run failed the 1e-6 tolerance at 2.4e-6 because per-column float32 sums are that inaccurate; the cause was verified on the worst cell and the statistics were recomputed in float64 and rerun; see the note in the preregistration.)

## Headline (mean over the 10 seeds; wrapped error = mean absolute circular error)
| Cohort | R2 recurrent | R2 W'=0 | R2 gain | Wrapped error recurrent | Wrapped error W'=0 | Reduction |
|---|---|---|---|---|---|---|
| Original test subjects (pooled per seed) | 0.913 | 0.893 | +0.020 | 11.63 deg (3.23% of cycle) | 12.69 deg (3.52%) | 1.06 deg |
| New subjects AB15-AB30 (pooled per seed) | 0.876 | 0.846 | +0.030 | 14.16 deg (3.93%) | 15.43 deg (4.29%) | 1.27 deg |
Positive gain in 10 of 10 seeds for both R2 and wrapped error in both cohorts. Cell level (subject x seed): new cohort R2 gain +0.030 [95% two-way cluster bootstrap +0.013, +0.052], positive in 104/130 cells; wrapped mean-error reduction +1.30 deg [+0.40, +2.45], positive in 96/130; original cohort +0.020 [+0.016, +0.025], 19/20 cells; +1.04 deg [+0.65, +1.42], 17/20.

## Where the gain lives (new cohort)
All 13 subjects have a positive mean R2 gain, but it is very uneven: AB15 +0.114 (R2 0.78 vs 0.67; wrapped error 21.6 vs 27.4 deg), AB30 +0.052, AB27 +0.036, AB20 +0.035; AB18 and AB24 about +0.002 (their wrapped error is slightly worse with recurrence, -0.4 and -0.2 deg); AB16 +0.015 but positive in only 4 of 10 seeds. Variation of the cell gains: SD of subject means 0.029, SD of seed means 0.018, residual subject x seed SD 0.031. Post hoc (not pre-registered): leaving out AB15 gives +0.023 (still positive in 94/120 cells; wrapped error reduction +0.92 deg); leaving out any one subject keeps the mean between +0.023 and +0.032. Original cohort: all 7 test subjects positive (+0.013 to +0.029), seed means +0.009 to +0.034.

## Not shown here / caveats
- Seeds change both the training subjects and the model initialisation, so seed spread includes both. The original cohort has 2 test subjects per seed (each subject appears in 2-4 seeds), so seed and subject effects are not crossed there.
- Gains are modest (about 1-1.3 degrees, roughly 0.3% of the gait cycle) and strongly subject-dependent; the 95% bootstrap interval of the new-cohort gain is wide because of that.

## Addendum: metrics aligned with Tang, Shushtari and Arami (2024, Sensors 24:2390), as Nick suggested (PREREGISTRATION_15 Addendum A)
That paper's "spatial" error is the angle between the predicted and true (sin, cos) vectors as a fraction of the cycle (spatial RMSE and spatial MAE, in percent). Our wrapped error is the same quantity (degrees / 3.6). Their temporal heel-strike error and leave-one-condition-out evaluation are not computed here.

| Cohort (mean over 10 seeds) | sMAE recurrent | sMAE W'=0 | sRMSE recurrent | sRMSE W'=0 |
|---|---|---|---|---|
| Original test subjects | 3.23% | 3.52% | 4.51% | 4.86% |
| New subjects | 3.93% | 4.29% | 5.58% | 6.15% |

Paired two-sided Wilcoxon signed-rank tests (recurrent vs W'=0), unadjusted p (Bonferroni over 6 in brackets): over seeds (n = 10) R2, sMAE and sRMSE are each better with recurrence in 10/10 seeds, p = .002 (.012) in both cohorts. Over subjects (per-subject mean over seeds): new cohort R2 13/13, p = .0002 (.001); sMAE and sRMSE 11/13, p = .003 (.021); original cohort 7/7 for all three, p = .016 (.094, not significant after adjustment with n = 7). Caveats: the seed-level tests treat seeds as independent although the 13 new test subjects are shared across all seeds (so the seed-level p-values are likely optimistic); n = 7 original test subjects cannot reach significance after Bonferroni; the subject-level tests are the more relevant ones. sRMSE reduction is concentrated in AB15 (+2.35 points of cycle) and spread thinly elsewhere (AB18 -0.19, AB24 -0.02).
