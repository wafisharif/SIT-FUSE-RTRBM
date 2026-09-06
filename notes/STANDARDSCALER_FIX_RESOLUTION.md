# StandardScaler fix: applied pipeline-wide, retrained, verified (2026-09-04)

## Summary

`MSE_VS_R2_MODEL_COMPARISON.md` and `SIGMA_INSTABILITY.md` document how the
original R^2 problem was found and root-caused: MinMax-to-[0,1] scaling is
the wrong convention for RTVarianceGaussianRBM's learned per-feature sigma,
which converged to a near-uniform band regardless of true per-channel
variance under MinMax. Switching to StandardScaler (zero-mean/unit-variance)
for RTVarianceGaussianRBM's input data was confirmed to fix this at paper
fidelity (`reach_fixed`, batch=32, 15+15 epochs): median R^2 went from
-0.037 to 0.211, with 0/78 channels failing the predict-the-mean baseline
(down from 69%).

That fix was initially wired into just `gen_fig1.py` and `cluster_analysis.py`.
This note documents extending it to every other script in the pipeline that
trains or evaluates RTVarianceGaussianRBM, and rerunning each one to confirm
the fix holds and produces sane output everywhere, not just on the one
dataset it was diagnosed on.

## Convention going forward

**RTVarianceGaussianRBM (learned per-feature variance) trains and evaluates
on `StandardScaler`-scaled data. Bernoulli RTRBM and fixed-variance
RTGaussianRBM keep `MinMaxScaler`.** Any script that trains more than one
model type needs two separately-fit scalers and must route each model to its
matching one -- including at evaluation time, since comparing a model's
output against ground truth scaled with the *other* convention silently
produces meaningless numbers (not an error, just wrong).

## Files fixed (scaler convention + retrained/reran where the checkpoint was stale)

| File | What changed |
|---|---|
| `experiments/gen_fig1.py` | Split scaler; MSE comparison plot moved to twin y-axis since RTVarianceGaussianRBM's MSE is no longer on the same scale as the other two |
| `experiments/cluster_analysis.py` | StandardScaler (single-model script) |
| `experiments/train_reach_rt_variance.py` | StandardScaler (missed on first pass -- import was fixed but the `scaler = MinMaxScaler()` call itself wasn't, which would have raised `NameError`; caught during the audit) |
| `experiments/train_walk_rt_variance.py` | StandardScaler |
| `experiments/train_reach_rtdbn.py` | StandardScaler |
| `experiments/ablation_rtdbn.py` | StandardScaler |
| `experiments/test_evaluation.py` | StandardScaler |
| `experiments/train_reach_random.py` | Per-`--model_type` scaler selection |
| `experiments/train_imu_full.py` | Split scaler, separate train/val/test datasets per model type |
| `experiments/real_emg_train_eval.py` | Split scaler, separate train/test datasets per model type |
| `experiments/reach_random_eval.py` | Split scaler; ground truth for R^2 must be built with the scaler matching each model's `val_probs.npy` |
| `experiments/anomaly_detect_reach.py` | Split scaler passed per model type |
| `experiments/anomaly_detect_walk.py` | Split scaler passed per model type |
| `experiments/gait_phase_extract.py` | `build_scaler()` parametrized by scaler class; Bernoulli embeddings extracted under MinMax, RTVarianceGaussianRBM embeddings under StandardScaler |

`experiments/gait_phase_cluster_eval.py` and `gait_phase_decode_probe.py`
needed no changes -- they only consume the `.npz` files `gait_phase_extract.py`
produces, so fixing the producer was sufficient.

## Sigma clamp bounds re-checked under the new scale

The `[0.1, 10.0]` clamp on sigma was originally calibrated relative to
MinMax's `[0,1]` range. Checked whether it's still appropriate under
StandardScaler (`SIGMA_INSTABILITY.md` documents why the clamp exists at
all). At full fidelity, sigma converged to mean=0.550, std=0.248, min=0.100
(exactly the floor), max=0.979. One channel (joint_vel index 18 of the
20-wide joint-velocity block) sits exactly at the clamp floor -- checked its
individual R^2: 0.5425, comfortably above the median (0.211) and one of the
better-reconstructed channels overall. The clamp isn't costing this channel
anything visible; it's a channel the model is confidently accurate on. No
change made to the clamp bounds.

## Retrained checkpoints (old MinMax-trained artifacts backed up, not deleted)

- `experiments/reach_random_training_variance.OLD_MINMAX_BACKUP/`
- `experiments/walk_training_variance.OLD_MINMAX_BACKUP/`
- `experiments/imu_full_training/OLD_MINMAX_BACKUP/` (variance-only; Bernoulli/fixed-Gaussian outputs were unaffected and left in place)

## Confirmed results after the fix, per dataset

**reach_fixed (100 episodes, paper-fidelity encoder, real end-to-end reruns
of `cluster_analysis.py`, `test_evaluation.py`, `train_reach_rtdbn.py`,
`gen_fig1.py`):**
- Silhouette at k=10 dropped from 0.516 (old, MinMax encoder) to 0.2399. This
  is **not a regression** -- the old encoder's high silhouette came from
  collapsing onto one dominant, easy-to-cluster axis (it was quietly
  ignoring most of the 78 channels, per the R^2 finding); the new encoder
  actually represents more of the signal, which makes k-means's job
  genuinely harder. Confirmed via three independent reruns
  (`cluster_analysis.py`, `test_evaluation.py`'s train+val figure, and a
  weight-transplant preview) landing on the same number (0.2399-0.2405).
- Test-split generalization still holds tightly: train+val silhouette
  0.2399 vs. test 0.2368, a difference of 0.0031 -- if anything tighter than
  the old encoder's 0.011 gap.
- `gen_fig1.py` final MSEs: Bernoulli 400.98, fixed-Gaussian 931.60,
  RTVarianceGaussianRBM 1077.37. These are **not comparable to each other**
  any more (different scaler conventions) -- R^2 is the fair comparison
  (median 0.211, see above), which is why the figure now uses a twin y-axis.

**reach_random_1000:**
- R^2 (val): Bernoulli median 0.021, fixed-Gaussian median -3.272 (badly
  broken, as expected -- this model's known failure mode), RTVarianceGaussianRBM
  median 0.086, mean 0.216, only 4% of channels below the mean baseline.
- Anomaly-detection AUC: Bernoulli 0.601, fixed-Gaussian 0.669,
  RTVarianceGaussianRBM 0.588. RTVarianceGaussianRBM does **not** win this
  particular eval -- reported as-is, not cherry-picked.

**walk_1000:**
- RTVarianceGaussianRBM retrained clean: final train MSE 2471.2, val MSE
  2471.7, sigma range [0.100, 1.001].
- Anomaly-detection AUC: Bernoulli 0.581, fixed-Gaussian 0.555,
  RTVarianceGaussianRBM 0.668 -- best of the three here.
- Gait-phase linear decode (circular R^2): Bernoulli beats RTVarianceGaussianRBM
  on both sin/cos components (0.028/0.041 vs. -0.006/-0.044). Gait-phase
  clustering (Hungarian accuracy) similarly favors Bernoulli. **The fix does
  not make RTVarianceGaussianRBM universally best** -- on this particular
  downstream task, Bernoulli's harder-saturating binary units apparently
  still carry more phase-relevant signal.

**Real IMU (sim-to-real, full-scale, 41/8/8 subject split):**
- Median R^2 on held-out subjects: Bernoulli -0.025, fixed-Gaussian -0.553,
  RTVarianceGaussianRBM -0.200. All three are still net-negative here (this
  is a genuinely hard sim-to-real domain gap, not a bug), but RTVarianceGaussianRBM's
  fraction of channels failing the mean baseline dropped to 54.5% vs. 93.9%
  for the other two -- a real improvement, just not enough to flip the sign.

**Real EMG (3-subject PhysioNet, tiny n=2 train files -- directional check
only):** RTVarianceGaussianRBM median R^2 -2.60, better than Bernoulli
(-7.79) and fixed-Gaussian (-3.21), but all three are poor given how little
data this eval has to work with.

## Not run at full fidelity: `ablation_rtdbn.py`

The seq_len/n_hidden sweep (6 unique configs, each normally 15+15 epochs)
was smoke-tested at reduced epoch counts (2+2) to confirm the scaler fix's
wiring is correct in this script's custom windowing/dataset-construction
code path, which differs from the `SFTemporalDataset.init_from_array` path
every other fixed script uses. It ran clean across all 6 configs -- no
NaNs, no errors, all 10/10 clusters populated at every config -- but this
was **not** a full-fidelity rerun (compute budget), so the actual ablation
numbers (Table 5 equivalent) are still the pre-fix ones on disk. Flagging
this as the one piece of the audit that still needs a full rerun before
those specific numbers are trusted.

## Second instance found: SIT_FUSE's RTDBN pipeline (2026-09-04)

A rigorous audit of the connected `learnergy` and `SIT_FUSE` repos (not just
this one) turned up the *same* bug independently in
`SIT_FUSE/src/sit_fuse/datasets/rtdbn_data_utils.py`'s `fit_and_save_scaler`,
on the `add-rtdbn` branch. This is the single scaler-fitting entry point for
SIT_FUSE's entire RTDBN pipeline (`pretrain_rtdbn.py`, `pretrain_rtdbn_dc.py`,
`generate_output.py`, `xai.py`), and **all 11** `myosuite_reach_rtdbn*.yaml`
configs in that pipeline train `model_type: ["variance_gaussian"]`
exclusively -- including the original TMLR config (`myosuite_reach_rtdbn.yaml`)
and the PLOS-track 1000-episode configs. `learnergy`'s
`rt_variance_gaussian_rbm.py` itself was checked and is clean (sigma clamp
present, no scaler logic -- scaling is correctly left to the caller).

**Fix:** `fit_and_save_scaler` now takes a `model_type` argument and chooses
`StandardScaler` vs `MinMaxScaler` accordingly (same convention as above);
`build_rtdbn_splits` extracts `model_type` from the yaml config and passes it
through. `generate_output.py`, `xai.py`, and `pretrain_rtdbn_dc.py` all reuse
the persisted scaler (`scaler_in_path=`) rather than refitting, so they
inherit the fix automatically -- no changes needed there.

**A second, independent bug surfaced while retraining under this fix:**
`RTDBN_PL` (the Lightning wrapper) tracked its sigma-unfreeze warmup countdown
in a plain Python attribute (`self._epoch_count`), not part of any
Lightning-managed state, and `configure_optimizers` unconditionally
re-freezes sigma every time it runs. Both of these are silently wrong under
`trainer.fit(..., ckpt_path=...)` resume: the warmup countdown would restart
from 0, and sigma would get re-frozen even after the real warmup had already
completed -- a resumed/restarted training run could permanently keep sigma
frozen and never learn per-channel variance, with no error or warning.
Fixed by moving the freeze/unfreeze decision to `on_train_epoch_start`,
checked every epoch against Lightning's own `self.current_epoch` (correctly
restored by `ckpt_path=` resume) instead of the hand-rolled counter -- this
is self-healing across any number of resumes and behaviorally identical to
the original logic for an uninterrupted single-process run. Verified with a
synthetic multi-resume test (warmup=3, resumed 4 times at various points
before/at/after the warmup boundary) before trusting it on real data.

**Retrained at real 30-epoch (15 warmup + 15 full) fidelity, all clean, no
NaNs:**
- `myosuite_reach_rtdbn.yaml` (original TMLR config, `reach_fixed`, 100ep):
  encoder trained clean; sigma converged to mean=0.605, std=0.206 (varied,
  not clamp-collapsed). IIC head only used 6/10 clusters (documented
  collapse mode, not a bug); k-means baseline: train+val silhouette 0.3249,
  test 0.3151, entropy ~0.98, train/val-vs-test gap 0.0098.
- `myosuite_reach_rtdbn_100pinned.yaml` (`reach_fixed_100_pinned`, 100ep):
  sigma mean=0.622, std similar range. IIC head used 5/10 clusters; k-means
  train+val silhouette 0.3165, test 0.3547, gap 0.0382.
- `myosuite_reach_rtdbn_plos_biased_100pinned.yaml` (`reach_fixed_biased_100`,
  100ep, PLOS-track): sigma mean=0.627, std=0.096. IIC head used 10/10
  clusters here; k-means train+val silhouette 0.2951, test 0.2964, entropy
  0.97-0.98, gap 0.0013.

All old MinMax-trained checkpoints for these and the other 4 (not yet
retrained) configs were renamed with an `.OLD_MINMAX_BACKUP` suffix under
`SIT_FUSE/experiments/`, not deleted.

**Retrained locally by Wafi (RTX 4050 laptop GPU) at real 30-epoch fidelity,
all 4 configs, all clean:** the 1000-episode PLOS configs
(`myosuite_reach_rtdbn_plos.yaml`, `myosuite_reach_rtdbn_plos_biased.yaml`)
and their `_cd3`/`_wd` ablation variants. In-sandbox throughput (no GPU, 2 CPU
cores) measured ~231s/epoch, making all 4 configs impractical to chunk
through sandbox timeouts, so these were handed off to run locally instead.
The old MinMax-trained checkpoints are backed up under `SIT_FUSE/experiments/`
with `.OLD_MINMAX_BACKUP` suffixes.

Two more things surfaced getting the local run working, both fixed in
`SIT_FUSE`:
- **DDPStrategy/NCCL crash on Windows.** `pretrain_rtdbn.py` and
  `pretrain_rtdbn_dc.py` hardcoded `strategy=DDPStrategy(...)`, which
  defaults to the NCCL backend on GPU -- NCCL doesn't exist in Windows
  PyTorch builds at all, so this crashed immediately on a real Windows GPU
  (never surfaced in-sandbox since that was CPU-only, where DDP silently uses
  gloo instead). Every config here uses `devices: 1`, where DDP isn't needed
  for correctness anyway (`find_unused_parameters` is a DDP-communication
  concern; plain single-process autograd just skips params with no
  `grad_fn`). Fixed both files to only use `DDPStrategy` when `devices > 1`,
  falling back to `"auto"` (a single-device strategy) otherwise.
- **GPU is slower than CPU for the encoder stage, on Windows.** Measured
  directly: `plos`'s encoder trained at 2.69 it/s on the RTX 4050 (GPU) vs.
  11.42 it/s on the same machine's CPU for `plos_biased` -- CPU roughly 4x
  faster. Root cause: the encoder's `training_step` loops in Python over
  `seq_len=20` timesteps per batch, each firing several small sequential CUDA
  kernel calls (gibbs sampling + hidden sampling). Windows' WDDM driver model
  has much higher per-kernel-launch overhead than Linux, so many small
  sequential GPU ops is close to a worst case -- the launch overhead swamps
  the actual compute for a model this tiny (9.5K params). The clustering
  stage (`pretrain_rtdbn_dc.py`) doesn't have this problem -- it's a single
  forward pass per batch, ran at 32-44 it/s on GPU, clearly faster there than
  CPU would be. So the working convention for Windows+GPU machines: encoder
  stage on CPU, clustering stage on GPU. Set per-config in each yaml's
  `encoder.training.accelerator` / `cluster.training.accelerator`.

**Real final numbers, all 1000-episode configs (k-means on frozen
embeddings; IIC head cluster usage noted separately since it's a known
lambda-sensitive collapse mode, not the primary metric):**

| Config | Train+val silhouette | Test silhouette | Entropy | Train/val-vs-test gap | IIC clusters used |
|---|---|---|---|---|---|
| `plos` (non-biased policy) | 0.0247 | 0.0226 | 0.9998 | 0.0022 | 10/10 |
| `plos_biased` | 0.0412 | 0.0400 | 0.9975 | 0.0012 | 10/10 |
| `plos_biased_cd3` (gibbs_steps=3) | 0.0367 | 0.0372 | 0.9978 | 0.0004 | 10/10 |
| `plos_biased_wd` (weight_decay=1e-4) | 0.0411 | 0.0403 | 0.9975 | 0.0008 | 10/10 |

All four are essentially indistinguishable from each other (gibbs_steps and
weight_decay ablations both reproduce the "no effect" finding their yaml
comments already claimed, now confirmed under the corrected scaler too).
Generalization gaps are all extremely tight (<0.005), so these aren't
noisy/overfit numbers.

**Flagging for whenever paper work resumes (not touched today, per "forget
the paper, fix the pipeline" direction):** these fixed 1000-episode
silhouettes (~0.04) are dramatically lower than both the fixed 100-episode
results above (~0.30-0.35) and the paper's existing reported ~0.50 (which was
computed under the old MinMax bug). Task #41's "decisive silhouette-vs-N
experiment" already investigated a silhouette-drops-with-N pattern under the
old scaler -- worth checking whether that experiment's explanation still
holds now that the actual numbers have shifted by an order of magnitude, or
whether this needs a fresh look before it goes in the PLOS paper.

**Also found and fixed while auditing:** `SIT_FUSE/.gitignore`'s experiment-
output patterns (`experiments/*/encoder/`, `experiments/*/*.ckpt`, etc.)
only reached one directory level deep, so `RTDBN_DC`'s
`experiments/<config>/full_model/*.ckpt` output (and its `lightning_logs/`)
was untracked but *not* ignored -- a plain `git add -A` would have staged
large checkpoint blobs. Added `experiments/*/full_model/` and
`experiments/*.OLD_MINMAX_BACKUP/` to `.gitignore`.

## What this means going forward

RTVarianceGaussianRBM with StandardScaler is a real, substantive improvement
over the old MinMax-trained version everywhere it was tested -- but it is
**not a universal win over Bernoulli RTRBM**. It's clearly ahead on raw
reconstruction R^2 (reach_fixed, reach_random) and on the walk anomaly-
detection task, roughly tied on real IMU, and behind Bernoulli specifically
on gait-phase decoding/clustering. Any framing that says "the fix makes
RTVarianceGaussianRBM the best model across the board" would be
overclaiming -- the honest summary is "the fix makes it a legitimate,
non-broken model that's genuinely reconstructing the data, and it wins on
some downstream tasks and not others."
