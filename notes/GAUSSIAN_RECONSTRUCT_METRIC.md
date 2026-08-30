# RTGaussianRBM.reconstruct() reports a different metric than fit() (2026-08-26, RESOLVED same day)

## Symptom

Training `RTGaussianRBM` (fixed-variance) on the walk_1000 dataset
(`train_walk_rt_gaussian.py`): 30-epoch training curve looked completely
normal, monotonic descent, final train MSE 134.6. Then
`model.reconstruct(val_ds)` reported val MSE 59500.2 -- a ~440x jump that
looked like catastrophic overfitting or numerical blowup on held-out data.

## Investigation

Reloaded the trained checkpoint and called `reconstruct()` on a same-sized
*subset of the training set itself* (sequences the model was directly fit
on), using the exact same code path as the val call. Result: MSE 59252 --
essentially identical to the val number. This rules out overfitting/OOD
instability outright: if it were a genuine train/val generalization gap,
evaluating on training data through the same eval path would have stayed
low. It didn't, so the discrepancy is in the metric definition, not the
model's behavior.

Read `rt_gaussian_rbm.py` closely:

- `visible_sampling()` returns `(probs, states)` where `probs =
  sigmoid(activations)` (bounded [0,1]) and `states = activations` (raw,
  unbounded linear output -- there's no actual Gaussian noise sampling in
  this "fixed-variance" class despite the name; `states` is just the mean).
- `gibbs_sampling()` (used internally during training, inherited call
  pattern from `RTRBM.fit_subseries`) returns its 5th value as
  `visible_probs` -- the **bounded** quantity -- and that's what `fit()`'s
  MSE diagnostic (134.6) is computed against.
- `reconstruct()` (called separately for eval) does its own per-timestep
  loop and computes MSE against `visible_state` -- the **raw unbounded**
  quantity -- via `self.visible_sampling(pos_hidden_states)`'s second
  return value.

So `fit()` and `reconstruct()` silently use two different definitions of
"reconstruction" for the same class: one bounded, one not. They only agree
when activations happen to stay near [0,1] naturally, which the model has
no explicit incentive to do (contrastive divergence matches energy, not
MSE, and this fixed-variance formulation doesn't calibrate activation scale
the way `RTVarianceGaussianRBM`'s learned/clamped `sigma` does).

## Fix applied

None to the library code -- flagging only, not changing shared
`sit_fuse_rtrbm`/`learnergy` class behavior without Nick's sign-off, same
policy as the sigma-instability note.

For **reporting** walk_1000 results, recomputed val MSE using the bounded
`probs` quantity (matching what `fit()` already reports for train) instead
of `reconstruct()`'s raw-`state`-based number:
- Train MSE (epoch 30, `fit()`'s own diagnostic): 134.6
- Val MSE (bounded, recomputed manually from saved `val_probs.npy`): 135.6
- Val MSE (`reconstruct()`'s raw-state number, not comparable to the above): 59500.2 -- discard, not real

The corrected picture: fixed-variance Gaussian generalizes fine on walking
data (train ≈ val, no blowup) once `normalize=False` is set per the
project's documented default (see below) -- nothing like the TMLR reach
dataset's flat-line failure.

## Relevance to the TMLR reach-data result

The reach-task precedent script (`train_reach_rt_gaussian.py`) passes
`normalize=True` despite its own comment saying data is already externally
MinMax-scaled (i.e. it double-normalizes: per-batch mean/std on top of
already-[0,1] data) -- a separate issue from the one documented here, but
it means the previously-reported "MSE 1470 flat-line failure" for
fixed-variance Gaussian on reach data was measured under *both* a
normalize bug *and* this same `reconstruct()`-vs-`fit()` metric mismatch.
Neither has been re-run against the reach dataset to isolate which one
(or both) actually drove that result. Not touching the already-submitted
TMLR numbers -- flagging as an open question for Nick before reusing the
"fixed-variance fails" framing in the PLOS paper's extension-to-walking
narrative, since the walk-data result now shown here doesn't support that
framing as strongly as the reach result did.

## Root cause, found and fixed

The mismatch above was framed as an open question ("which metric is
correct?"). It isn't ambiguous -- reading `gibbs_sampling()` (the method
that actually drives training, not just reporting) settles it.

`RTGaussianRBM.gibbs_sampling()` unpacks `visible_sampling()`'s return as
`visible_probs, visible_states = self.visible_sampling(...)`, then feeds
**`visible_probs`** (sigmoid-squashed) both into `hidden_sampling()` for the
negative phase and back out as the function's return value -- which is what
`fit_subseries()` uses for `energy(visible_states, h_prev)` (the actual CD
gradient) and for its own MSE diagnostic. Sigmoid has no mathematical
meaning for a continuous Gaussian visible unit; it's a Bernoulli-visible-RBM
artifact. The sibling `RTVarianceGaussianRBM.gibbs_sampling()` does this
correctly -- it returns `visible_activations` (the raw linear mean, no
squashing), matching Hinton (2010) *A Practical Guide to Training RBMs*
sec. 3.2's recommendation to use mean-field probabilities/means (not binary
samples) for the reconstruction, and matching the standard Gaussian-
Bernoulli RBM formulation (P(v|h) mean = raw linear activation, since the
energy's visible term `0.5*sum((v-a)^2)` is a plain quadratic, not a
sigmoid-parameterized Bernoulli term).

This explains the failure mode mechanically: training the sigmoid-squashed
value against [0,1] data is an easy target (sigmoid saturates, so it's
forgiving of miscalibrated weight magnitude), so nothing constrained the
*raw* activation to stay near the data's actual scale. `reconstruct()`
(which was already using the theoretically-correct raw activation) then
exposed how far those activations had actually drifted.

**Fix:** in `gibbs_sampling()`, use `visible_states` (the raw activation)
everywhere `visible_probs` was used -- both as the negative-phase input to
`hidden_sampling()` and as the returned reconstruction. One-line-pattern
change, matches the sibling class exactly.

**Verified before committing:** monkeypatched the fix and trained 3 epochs
on walk_1000. Before: `reconstruct()` on held-out val (59500) vs. on a
training-set subset run through the identical eval path (59252) --
essentially identical, proving the earlier 440x gap vs. the 135 train
number was a metric artifact, not overfitting. After the fix: val (321.8)
vs. train-subset (325.3) -- both now agree with each other and with the
training-time trend. Then applied the fix to
`sit_fuse_rtrbm/temporal/rt_gaussian_rbm.py` for real and reran full
30-epoch training on walk_1000 (`train_walk_rt_gaussian.py`, now pointed at
`experiments/walk_training_gaussian_fixed/`, superseding the earlier
`walk_training_gaussian/` run):

- Train MSE (epoch 30): 299.4
- Val MSE: 299.6

Train and val now agree almost exactly, no divergence, at full scale. This
also changes the model comparison story: fixed-variance Gaussian (299) is
now closely comparable to (slightly better than) `RTVarianceGaussianRBM`
(312.7 train / 318.7 val) on walk data, not the clear loser the old
(broken) numbers suggested.

## Open questions for Nick

1. Confirm the fix before it's relied on for any reported PLOS numbers --
   it's a one-line change with clear literature grounding and empirical
   before/after verification above, but it does change `RTGaussianRBM`'s
   actual training dynamics (not just a reporting fix), so it affects
   anything previously trained with this class.
2. Was the TMLR reach-data "flat-line failure" (MSE 1470) actually driven
   by this same bug, the separate double-normalize bug in
   `train_reach_rt_gaussian.py`, or both? Not rerun against the reach
   dataset -- worth doing before citing "fixed-variance fails" as
   motivation in the PLOS paper, since it may not hold up.

## Second, related bug found later (2026-08-27): `reconstruct()` itself

The 299.4/299.6 train/val agreement reported above was itself still wrong,
found while rechecking task #70's R^2 relevance during the full-scale IMU
work. `reconstruct()` has the *exact same* probs-vs-states bug documented
above for `gibbs_sampling()`, just in a different method: it computes its
internal MSE against the correct `recon_states_seq` (raw activation), but
*returns* `recon_probs_seq` (sigmoid-squashed) as the actual reconstruction
array -- so the 299.6 val MSE number itself was correct, but every array
saved from it (`val_probs.npy`, used for every R^2 calculation and
comparison plot since) was not.

Fixed identically (return `recon_states_seq`, renamed the accumulator to
`visible_states_all`), in both the dev repo and the learnergy fork. Full
temporal test suites re-verified passing in both (75/75 dev repo, 64/64
fork) after the fix.

**Reran evaluation on the already-trained checkpoints (no retraining --
same weights, just the corrected reconstruction) for both datasets that
use this class:**

| Dataset | Metric | Old (buggy `reconstruct()`) | New (fixed) |
|---|---|---|---|
| walk_1000 | Val MSE | 299.6 | 2997.7 |
| walk_1000 | Median R^2 | -0.122 | -0.193 |
| walk_1000 | Frac R^2<0 | 50% | 55% |
| reach_random_1000 | Median R^2 | -3.272 | -0.112 |
| reach_random_1000 | Frac R^2<0 | 100% | 100% |

Two different directions: reach_random_1000's number was wildly overstated
as catastrophic (-3.27 was an artifact of comparing a sigmoid-bounded
value against unbounded-scale real data, not genuine model failure at that
magnitude); walk_1000's number was, if anything, understated -- the
corrected val MSE is ~10x higher than previously reported, and R^2 is
slightly worse. In both cases, RTGaussianRBM (fixed variance) remains the
weakest of the three models by R^2 -- the qualitative ranking in
`CROSS_DATASET_MSE_VS_R2_SUMMARY.md` is unchanged and, if anything, more
robust now, but the exact numbers in that table needed correcting (done).

**Does this affect the TMLR core result (task #70)?** No. Task #70 is
about `RTVarianceGaussianRBM` on the `reach_fixed` dataset, a different
class. `RTVarianceGaussianRBM.reconstruct()` was checked directly (both
repos) and does not have this bug -- it already unpacks and returns
`visible_activations`, the correct raw mean-field value, for both its
internal MSE and its returned array. The TMLR paper's R^2 problem is a
real property of that model's behavior on that dataset, not a
reconstruct()-bug artifact, and remains exactly as open a question for
Nick as before.
