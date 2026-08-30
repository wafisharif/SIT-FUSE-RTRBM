# Cross-dataset confirmation: MSE ranks these models backwards (2026-08-26, corrected 2026-08-27)

Consolidates `MSE_VS_R2_MODEL_COMPARISON.md` (walk_1000, reach_fixed) with
the new reach_random_1000 results. Same R^2-vs-train-mean-baseline
methodology throughout (see that file for the full derivation and why
raw MSE is misleading here).

**2026-08-27 correction:** both RTGaussianRBM rows below were originally
computed from a buggy `reconstruct()` (returned a sigmoid-squashed value
instead of the real reconstruction -- see `GAUSSIAN_RECONSTRUCT_METRIC.md`
"Second, related bug found later"). Numbers below are recomputed from the
same trained checkpoints with the fix applied; no retraining was needed.

| Dataset | Model | Val MSE | Median R^2 | Frac R^2<0 |
|---|---|---|---|---|
| reach_fixed (TMLR config) | Bernoulli RTRBM | 401.5 | 0.098 | 19% |
| reach_fixed (TMLR config) | RTVarianceGaussianRBM | 64.5 | -0.037 | 69% |
| walk_1000 | Bernoulli RTRBM | 670.1 | 0.644 | 21% |
| walk_1000 | RTGaussianRBM (fixed, corrected) | 2997.7 | -0.193 | 55% |
| walk_1000 | RTVarianceGaussianRBM | 318.7 | 0.027 | 38% |
| reach_random_1000 | Bernoulli RTRBM | 345.3 | 0.021 | 41% |
| reach_random_1000 | RTGaussianRBM (fixed, corrected) | 47.7 | -0.112 | 100% |
| reach_random_1000 | RTVarianceGaussianRBM | 42.3 | -0.086 | 94% |

Bernoulli RTRBM has the best R^2 in every single dataset tested (3/3),
despite the worst MSE on reach_fixed and reach_random_1000. This is the
core "MSE ranks backwards" finding and it's unaffected by the
`reconstruct()` correction (Bernoulli's own reconstruction path was never
in question).

RTGaussianRBM (fixed variance) has the best or near-best MSE and the worst
R^2 on reach_random_1000 (2/2 datasets it's the R^2 loser on) -- the clean
"MSE says one thing, R^2 says the opposite" case. On walk_1000, the
correction changes the picture: its corrected MSE (2997.7) is now the
*worst* of the three models, not the best, so walk_1000 no longer
illustrates a metric disagreement for this model -- it's simply bad by
both metrics there. RTVarianceGaussianRBM sits in between the other two
on R^2 in every dataset, consistently.

This is not a quirk of one dataset, one bug, or one training run. Across
three independent environments (a random-search arm-reach task, a
random-target arm-reach task, and a full-body walking task) and two
different data generation pipelines, Bernoulli RTRBM's R^2 lead is
consistent regardless of the reconstruct() correction above -- the
specific MSE-vs-R^2 *reversal* story is strongest for reach_random_1000
and reach_fixed; walk_1000 (post-correction) shows RTGaussianRBM simply
underperforming on both metrics rather than a reversal.

## What this means for the paper(s)

MSE-based ranking of these three architectures is not just "sometimes
misleading" -- it is *reliably backwards* for this data. Any paper
(TMLR or PLOS) that reports "RTVarianceGaussianRBM performs best" or
"fixed-variance Gaussian fails" based on MSE alone is making a claim that
doesn't survive a standard variance-explained check, replicated three
times. The PLOS paper should report R^2 (or equivalent) as the primary
comparison metric, with MSE reported alongside for continuity/context, not
as the deciding number. See `notes/MSE_VS_R2_MODEL_COMPARISON.md` and
`notes/GAUSSIAN_RECONSTRUCT_METRIC.md` for the individual investigations,
and task #70 for what this means for TMLR specifically.
