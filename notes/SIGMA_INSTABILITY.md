# Sigma numerical instability -- root cause of the degenerate 1000-episode clustering (2026-08-22)

## Symptom

The 1000-episode PLOS encoder run produced embeddings that k-means clustered
into one dominant cluster (89.8% of train+val, 89.5% of test) plus several
near-empty ones -- silhouette 0.88 (misleadingly high, inflated by a few
tiny well-separated slivers) but entropy 0.21 (severely imbalanced, vs.
~0.93 for the 100-episode run).

## Investigation

First hypothesis (checked, then ruled out): MinMax-scaling outliers.
Printed embedding L2-norm stats for both runs. If a few extreme input
values were stretching the scaler and producing outlier embeddings, norm
spread should be wide. It wasn't -- 1000-episode embeddings were actually
*more* tightly clustered in norm (std/mean = 0.17%) than the 100-episode
run's (0.74%). This hypothesis doesn't fit the data and was dropped rather
than forced.

Second check: inspected `lightning_logs/*/metrics.csv` from both encoder
runs directly (no retraining needed -- PyTorch Lightning's CSVLogger had
already recorded per-epoch `train_loss`/`val_loss` from the runs that had
already happened). This is where the real finding is:

**100-episode run** (`sigma` unfreezes at epoch 15 per the two-phase warmup
schedule): `val_loss` grows steadily from -29.8 (epoch 15) to -85.1 (epoch
27), then explodes to -3,564 (epoch 28) and -148,162 (epoch 29). Training
stopped at epoch 30 -- one to two epochs into the blowup.

**1000-episode run** (same schedule, same epoch count, but 2888
steps/epoch instead of 289 -- 10x more gradient updates per epoch):
`val_loss` grows from -29.2 (epoch 15) to -77.7 (epoch 16), then explodes
to -750,927 by epoch 17 and stays in the tens-to-hundreds-of-millions range
through epoch 29 -- 13 full epochs of runaway divergence baked into the
final checkpoint, not 1-2.

**Conclusion: this was never a "10x more data breaks clustering" problem.**
It's that `sigma` (RTVarianceGaussianRBM's learned per-feature variance)
becomes numerically unstable a roughly-fixed number of gradient steps after
unfreezing, regardless of epoch count. More steps/epoch just means the
1000-episode run reached that same step count in far fewer wall-clock
epochs. The 100-episode run's "good" 0.50 silhouette / 0.93 entropy result
was not actually stable -- it was saved one epoch before hitting the same
cliff the 1000-episode run fully went over.

## Mechanism

Read `RTVarianceGaussianRBM.hidden_sampling` / `.energy`
(`learnergy/models/temporal/rt_variance_gaussian_rbm.py`): `sigma` divides
directly into the activations (`v / sigma^2`). `sigma` is an unbounded
`nn.Parameter` with no floor -- nothing stops a gradient step from pushing
it toward zero. `c.EPSILON` (1e-10, in `learnergy/utils/constants.py`) is
nowhere near large enough to protect against this. Once sigma drifts down
even slightly: `v/sigma^2` inflates -> gradients inflate -> sigma gets
pushed down further -> repeat. Classic positive-feedback numerical
runaway.

Confirmed this pattern is inherited from Learnergy's own upstream
non-temporal `VarianceGaussianRBM` (`learnergy/models/gaussian/gaussian_rbm.py`,
line ~593) -- identical unguarded `sigma` parameter, identical
`v / sigma^2` division. Not something introduced by this project's temporal
extension; it was already latent in the base library and had apparently
never been run for enough post-unfreeze gradient steps to surface before.

Separately noticed but NOT changed here: `visible_sampling` passes
`torch.pow(sigma, 2)` as the `std` argument to `torch.normal(mean, std)`,
while `hidden_sampling`/`energy` treat `sigma^2` as the *variance* (i.e.
`sigma` as std) in the energy denominator -- the same quantity is used as
both std and variance depending on which method you're in. This exact
pattern also exists unmodified in the upstream base class, so it's not
project-specific either, but it's a real semantic inconsistency worth
flagging for Nick separately from the instability fix -- it touches the
model's actual generative definition, not just numerical safety, so it
shouldn't be changed without his sign-off.

## Fix applied

**First attempt (incomplete, corrected below):** added a clamp on `sigma`
immediately after the optimizer step in `fit_subseries`
(`rt_variance_gaussian_rbm.py`): `self.sigma.data.clamp_(min=0.1, max=10.0)`.

Verified this DIDN'T work by rerunning the 100-episode encoder and reading
the new `metrics.csv`: loss values were bit-for-bit identical to the
pre-fix run, all the way through the same epoch-29 blowup to
-1,661,812.5. With everything seeded, identical results through a genuine
behavior change would be essentially impossible -- this was direct proof
the clamp code path never executed, not just "still broken."

**Root cause of the incomplete fix:** `RTDBN_PL.training_step()`
(`SIT_FUSE/src/sit_fuse/models/encoders/rtdbn_pl.py`) implements its own
manual Gibbs-sampling training loop directly -- calls
`model.gibbs_sampling()` / `model.energy()` / `model.hidden_sampling()` and
returns the loss for PyTorch Lightning's automatic optimization to handle.
It never calls `RTVarianceGaussianRBM.fit_subseries()`. The clamp added
there is real and correct for whatever DOES call `fit_subseries` (e.g. the
dev-repo path, if it uses that method), but was dead code for this
pipeline specifically.

**Actual fix:** added `on_train_batch_end()` to `RTDBN_PL`, clamping
`self.model.sigma.data` to `[0.1, 10.0]` after every optimizer step,
regardless of which training loop produced it. This is the level the
pipeline in this repo actually executes at.

Both clamps are numerical safety nets, not semantic changes -- neither
alters behavior anywhere sigma was already in a reasonable range, they
only stop the specific runaway. Same category as the gradient-norm
clipping already present in `fit_subseries`.

## Open questions for Nick

1. **RESOLVED (2026-08-23):** the dev-repo path (`sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm.RTVarianceGaussianRBM`,
   which produced the TMLR paper's reported silhouette=0.501/entropy=0.928
   numbers via `experiments/cluster_analysis.py`) is a SEPARATE copy of this
   model, not the shared `learnergy` library -- and it had NO clamp at all,
   not even the incomplete first attempt. Confirmed `RTRBM.fit()` calls
   `fit_subseries()` directly, so a clamp added there does take effect
   (unlike the SIT_FUSE Lightning path, which needed the hook workaround).
   Added the same `sigma.data.clamp_(min=0.1, max=10.0)` fix to this file
   and reran `cluster_analysis.py` end to end on the original 100-episode
   `data/reach_fixed` dataset (same 78-dim data, config unchanged: seq_len=20,
   n_hidden=64, 15 warmup + 15 full epochs). Result at k=10, post-fix:
   silhouette=0.4530, entropy=0.9817, 10/10 clusters used (pre-fix backup
   kept at `experiments/cluster_analysis/cluster_sweep_results_PRE_CLAMP_FIX.csv`
   for comparison: silhouette=0.5010, entropy=0.9276). Silhouette drops
   modestly, entropy improves -- nothing resembling the PLOS 1000-episode
   collapse (silhouette 0.02). Conclusion: the TMLR clustering result is
   real and holds up under the fix; it just needs to be reported as the
   post-fix number, honestly labeled as the numerically-safeguarded result.
2. **Is 0.1-10.0 the right clamp range?** Chosen conservatively for
   MinMax-scaled-to-[0,1] data; reasonable but not derived from anything
   more principled than "an order of magnitude of headroom in each
   direction." Worth a second opinion, especially before this same model
   trains on real (non-simulated) sensor data with different scale
   properties.
3. **The visible_sampling std-vs-variance inconsistency noted above** --
   separate from the instability fix, may or may not matter for actual
   results, needs Nick's read before touching it.

## Status

SIT_FUSE pipeline (PLOS): both 100- and 1000-episode configs reran with the
`on_train_batch_end` clamp in place. 100-episode result is healthy. The
1000-episode result revealed a second, distinct problem: sigma pinned at
the clamp floor for ~30/80 features, concentrated in the noise-driven
`act`/`tip_pos`/`reach_err` block, traced back to the random-action data
generation policy (not the clamp itself). This is being addressed
separately as the SIT-FUSE-RTRBM/PLOS work moves into its own fork of the
SIT_FUSE pipeline, kept isolated from the now-corrected TMLR path below.
A dedicated note documenting this investigation is still to be written.

Dev-repo (TMLR): resolved, see open question 1 above. Reported numbers
should be updated to the post-fix values (silhouette=0.4530,
entropy=0.9817 at k=10, 100 episodes, 70/15/15 split) -- see
`docs/paper/TMLR_CORRECTIONS.md` for the exact paper text changes needed.
