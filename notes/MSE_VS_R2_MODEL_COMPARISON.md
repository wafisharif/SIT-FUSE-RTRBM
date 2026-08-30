# Raw MSE is a misleading metric for comparing these models (2026-08-26)

## Why I checked this

After fixing `RTGaussianRBM`'s `gibbs_sampling` bug (see
`GAUSSIAN_RECONSTRUCT_METRIC.md`), walk_1000 retraining gave train MSE
299.4 and an initially-reported val MSE of 299.6 that looked like the best
of the three model types. That val MSE turned out to be wrong too --
`reconstruct()` had its own separate bug (see "Second, related bug found
later" in that same note); the corrected val MSE is 2997.7, the *worst*
of the three, not the best. Before either number was trusted as "fixed-
variance Gaussian wins," checked whether the reconstruction was actually
tracking real per-timestep dynamics, not just achieving a low number --
which is the R^2 check below.

## Finding: MSE can be low because a model learned to predict roughly the
mean of each feature, not because it's tracking the signal

Computed R^2 per feature on val data (1 - SS_res/SS_tot against each
feature's own mean -- the standard check for "does this model beat the
trivial predict-the-mean baseline"):

| Model | Median R^2 | Mean R^2 | Val MSE |
|---|---|---|---|
| Bernoulli RTRBM | 0.644 | 0.412 | 670.1 |
| RTVarianceGaussianRBM | 0.027 | -0.075 | 318.7 |
| RTGaussianRBM (fixed-var, gibbs fix applied) | -0.193 | -0.317 | 2997.7 |

(RTGaussianRBM row corrected 2026-08-27: `reconstruct()` had a second,
separate bug from the `gibbs_sampling` one -- see "Second, related bug
found later" in `GAUSSIAN_RECONSTRUCT_METRIC.md`. Same trained checkpoint,
no retraining; only the reconstruction/metric was wrong.)

On walk_1000, once both bugs are corrected, RTGaussianRBM is simply the
worst model by both MSE and R^2 -- not a metric disagreement here.
Bernoulli RTRBM has the best R^2 (median 0.64, only 21% of features worse
than predicting the mean) despite a higher MSE than RTVarianceGaussianRBM;
RTGaussianRBM is genuinely bad at this task regardless of which metric is
used -- more than half its features do worse than the trivial mean
baseline, i.e. it converged to something close to a constant-per-feature
predictor. (The MSE-vs-R^2 *reversal* pattern -- a model winning on MSE
while losing badly on R^2 -- is demonstrated more cleanly by the reach
datasets below and in `CROSS_DATASET_MSE_VS_R2_SUMMARY.md`.)

Confirmed this isn't specific to walk data or an artifact of the earlier
bug: reran the RTGaussianRBM training on the reach-task config from
`gen_fig1.py` (78-dim, 70 train episodes, seq_len=20) with two settings:

- `normalize=True` (matches the original paper figure, gibbs fix applied):
  MSE still decreasing at epoch 30 (933.8, vs. the original ~1470,
  plateaued by epoch ~10) -- clearly better, and per-feature variance
  checks show a genuine mix: some channels track well (ratio~0.93), a few
  are still essentially flat (ratio~0.01).
- `normalize=False` (matches the project's stated preferred default):
  converges *fast* to MSE~80 by epoch 3 and sits there -- looks great on
  MSE alone, but every single one of 78 features has reconstructed
  variance under 10% of real variance. Comprehensively flat, just a very
  cheap-to-achieve flat given the data's scale.

So the pattern holds across both datasets: RTGaussianRBM (fixed variance)
reliably finds a low-MSE, near-constant solution rather than genuinely
modeling the signal, regardless of the `normalize` setting or the
`gibbs_sampling` fix. The fix corrected a real inconsistency (train/eval
metrics disagreeing, gradients computed against the wrong quantity) but it
does not mean this model architecture is actually good at this task --
those are separate questions, and conflating "internally consistent" with
"performs well" was the mistake almost made here.

RTVarianceGaussianRBM sits in between -- clearly better than fixed-variance
at tracking real structure (median R^2 0.03 vs. -0.12, only 38% of features
below the mean-baseline vs. 50%), but nowhere near Bernoulli RTRBM's 0.64.
Its low MSE (312-318) is real progress over fixed-variance but still
substantially a "close to the mean, with real per-feature scale learned via
sigma" solution rather than one that tracks fine-grained timestep-to-
timestep motion the way the Bernoulli model does.

## Why Bernoulli does best on R^2 despite worst MSE

Speculative, not verified further: Bernoulli's sigmoid+Bernoulli-sampling
visible units are bounded and saturate hard, which forces the model to
commit to a specific high/low state rather than settling toward a smooth
central estimate -- structurally harder for it to collapse to a
constant-prediction shortcut, at the cost of a much larger absolute
reconstruction error on continuous-valued data it isn't actually suited to
representing.

## Implication -- do not report MSE alone

For any future model comparison in this project (walk data, reach data,
TMLR, PLOS), report R^2 (or an equivalent variance-explained /
predict-the-mean-baseline check) alongside MSE. MSE alone rewards
regression-to-the-mean behavior on this kind of physiologically-scaled,
slow-moving biomechanical time series, and can rank models exactly
backwards from which one is actually useful.

## Confirmed on the reach dataset too (not walk-data-specific)

Retrained RTVarianceGaussianRBM and Bernoulli RTRBM on the exact
`gen_fig1.py` reach config (78-dim, 70 train / 15 val episodes, seq_len=20,
seed=42) to check whether this pattern is specific to walk data or general.
Reproduced the paper's own numbers closely first, as a sanity check the
rerun is faithful: final train MSE 400.9 (paper reports Bernoulli MSE 401)
and 65.1 (paper reports RTVarianceGaussianRBM MSE 65-67) -- both match.

R^2 on held-out val (15 episodes):

| Model | Val MSE | Median R^2 | Mean R^2 | Frac R^2<0 |
|---|---|---|---|---|
| Bernoulli RTRBM | 401.5 | 0.098 | 0.289 | 19% |
| RTVarianceGaussianRBM | 64.5 | **-0.037** | 0.080 | 69% |

Same direction as walk data (Bernoulli beats variance-Gaussian on R^2
despite a much worse MSE), though the gap is smaller here. The TMLR
paper's central "RTVarianceGaussianRBM wins" claim, measured by its own
reported MSE, is reproduced exactly -- but on the majority of its 78
output channels (69%), it does no better than predicting each channel's
own mean value on held-out data. This is not a walk-data artifact or a
consequence of anything fixed today (this run used the unmodified
RTVarianceGaussianRBM class, no code changes) -- it's a property of how
MSE was used to declare a winner in the original TMLR analysis.

## Open questions for Nick

1. **This affects the TMLR paper's core result, not just a footnote.**
   The reach-data ranking (RTVarianceGaussianRBM "wins" at MSE 65-67) was
   reproduced exactly above, but under R^2 it's worse than a trivial
   per-feature mean predictor on 69% of channels on held-out data. Paper
   isn't submitted yet (pending arXiv endorsement) -- worth deciding with
   Nick whether/how to address this before it goes out, since it's a
   materially different conclusion, not a rounding difference.
2. Does this change which model should anchor RTDBN stacking (task #57,
   gait-phase clustering)? Bernoulli RTRBM now looks like the strongest
   single-model reconstruction result on walk data, which cuts against the
   "Bernoulli isn't suited to continuous data" framing used to justify
   moving to Gaussian variants in the first place -- worth a decision
   before building the clustering evaluation on top of a specific encoder.
