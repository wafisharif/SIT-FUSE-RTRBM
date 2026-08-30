# Real-data sim-to-real check (task #60) -- results (2026-08-26, updated 2026-08-27)

## Full-scale update (2026-08-27) -- supersedes the small-scale EMG check below

Ran the follow-up flagged in Open Item #1: the full PhysioNet dataset,
fetched outside the sandbox (user downloaded `IMU.tar.gz` directly and
supplied it), using the dataset's IMU-derived joint-angle kinematics
(`Joint_Angles_XZY.csv`, 66 channels, 60 Hz) rather than the small EMG
slice. 59 subjects x 3 walking speeds were in the archive; 57 subjects had
usable data (subject S24 is absent from the archive entirely, and all 3
of S47's `Joint_Angles_XZY.csv` files are empty (2 bytes) in the source
archive itself -- verified byte-for-byte, not an extraction artifact --
so both are excluded).

**Setup:** subject-level 70/15/15 split (41 train / 8 val / 8 test
subjects; a subject's sessions never span more than one split, so no
subject's individual gait signature leaks across train/test), 119/24/24
sessions. Non-overlapping seq_len=30 windows (half a gait cycle at
60 Hz): 14,336 train / 2,880 val / 2,880 test windows -- two orders of
magnitude more training data than the earlier 79-window EMG check.
MinMaxScaler fit on train subjects only. n_hidden=64. Same three model
classes, checkpointed/resumable training, 30 epochs each.

**Two real bugs found and fixed while getting this result** (not
pre-existing findings, both new to this run):

1. RTGaussianRBM's training diverged at this scale (learning_rate=0.01,
   the same value used for the small EMG check): train MSE climbed
   monotonically epoch over epoch instead of decreasing. Lowered to 0.001
   (matching the more conservative rate RTVarianceGaussianRBM already
   uses) and re-verified the loss curve actually converges before
   trusting any result from it.
2. `RTGaussianRBM.reconstruct()` (both the dev repo and the learnergy
   fork) returned the sigmoid-squashed `visible_prob` instead of the raw
   linear-activation `visible_state` -- the same bug class already found
   and fixed in `gibbs_sampling()` earlier this session, but in a
   different method that the earlier fix and its validation didn't cover.
   Internal training MSE was unaffected (it already used the correct
   value), but every *returned* reconstruction -- and therefore every R^2
   computed from it, including the small-scale EMG numbers below -- was
   comparing real data against a meaningless sigmoid-bounded value.
   Fixing it moved this run's Gaussian median R^2 from -2.65 to -0.55.
   Fixed in both repos; full temporal test suites re-verified passing
   (64/64 fork, 75/75 dev repo) after the fix.

**Results (test subjects, never seen during training):**

| Model | Test MSE | Median R^2 | Mean R^2 | Frac R^2 < 0 |
|---|---|---|---|---|
| Bernoulli RTRBM | 462.71 | -0.025 | -0.087 | 0.939 |
| RTGaussianRBM (fixed variance) | 23.99 | -0.546 | -1.495 | 0.939 |
| RTVarianceGaussianRBM | 20.71 | -0.460 | -1.392 | 0.879 |

(R^2 excludes 4 of 66 channels that are near-constant across the test
split -- e.g. ball-foot rotation channels recorded as ~0 for nearly every
frame in this dataset -- since R^2 is mathematically degenerate, not
just noisy, when the true test-set variance is ~0 regardless of
prediction quality.)

**What this changes vs. the small-scale check:** median R^2 for all three
models is dramatically closer to 0 (Bernoulli in particular is now
essentially at the train-mean baseline, -0.025, vs. -8.03 on 79 windows)
-- the small sample size, not an inherent ceiling on real-data
generalization, was the main driver of the earlier catastrophic numbers.
RTVarianceGaussianRBM now has the best test MSE and the best frac-R^2<0
(12.1% of channels positive, vs. Bernoulli's 6.1%), while Bernoulli still
has the best median R^2 -- the Bernoulli-vs-Variance ordering flagged as
unresolved in Open Item #2 is still genuinely mixed at full scale,
depending on which summary statistic is used, not resolved cleanly either
way. RTGaussianRBM (fixed variance) remains the weakest model by R^2,
consistent with every simulated dataset and the small-scale EMG check.

This full-scale, full-joint-kinematics result is the one that should go
in the paper; the EMG section below is kept for the record of what was
tried first and why, not as the reported number.

---

## Dataset and why

The data note calls for validating findings against real (non-simulated)
movement data. Chose the PhysioNet "multimodal gait dataset" (Katmah et
al. 2026, https://doi.org/10.13026/r0ea-7161, CC-BY 4.0, open access, no
credentialing) over CMU Mocap: it has real 12-channel lower-limb surface
EMG (muscle activation, mean-absolute-value envelope, ~16 Hz) recorded
from human subjects during actual treadmill walking at 0.5/0.75/1.0 m/s
-- the same underlying behavior (bipedal walking) as `walk_1000`, and,
unlike marker-based mocap, a modality that is mechanistically close to
MyoSuite's own muscle-actuated simulation.

**Note on the CMU-vs-PhysioNet decision (task #54):** the earlier session
that made this choice did not leave a record of it anywhere on disk (no
note, no task comment) -- checked `notes/`, `docs/dataset_note.md`,
`docs/project_plan.md` (all empty) and all three repos for
physionet/cmu/mocap references, found nothing. Re-made the decision here
rather than guessing at the earlier reasoning; PhysioNet was chosen this
time specifically because it doesn't require a credentialed access
request, unlike some other candidate real gait datasets, and could
plausibly be fetched under this sandbox's constraints.

## A real, hard constraint: this sandbox's network access is allowlisted

`mcp__workspace__bash` (curl/wget/python-requests) to physionet.org is
blocked outright by the sandbox's proxy allowlist (`403 blocked-by-
allowlist`, confirmed directly). Only a page-fetch tool is available for
outbound web access, and it truncates large responses -- individual EMG
CSVs (one per subject/speed, ~60s trials at ~16 Hz) come back capped at
their first ~13 seconds (~205 of ~960 rows) before truncation, and the
dataset's IMU (joint kinematics) data is only distributed as one 3.7GB
tar.gz, not fetchable at all under these constraints.

Given the per-file cost of retrieving and transcribing data through the
available tools, this run uses **3 subjects (S2, S3, S4) at 0.5 m/s,
39-48 timesteps each (132 timesteps total)** -- real, unmodified,
verbatim values from the source CSVs, just a small slice of a much larger
public dataset. This is explicitly a small-N directional check, not a
high-powered replication, and is reported as such.

## Setup

Train: S2, S3 (2 trials, 79 windows at seq_len=8). Test: S4 (1 trial, 32
windows). Too little data for a proper train/val/test split -- no
separate validation set, a real limitation. MinMaxScaler fit on train
only (S2, S3), applied to test (S4) -- i.e. test-time out-of-distribution
values are possible and, as it turns out, do occur (see below). Same
three model classes, same R^2-vs-train-mean-baseline methodology as
every other evaluation this session (`MSE_VS_R2_MODEL_COMPARISON.md`).

## Results

| Model | Test MSE (bounded array) | Median R^2 | Median R^2 (excl. one outlier channel) |
|---|---|---|---|
| Bernoulli RTRBM | 11.34 | -8.03 | -8.68 |
| RTGaussianRBM (fixed, corrected) | 11.10 | -37.26 | -40.78 |
| RTVarianceGaussianRBM | 11.38 | -7.45 | -10.46 |

All three models generalize very poorly in absolute terms (R^2 far below
0 for all three, meaning all three do worse on held-out real data than
just predicting each channel's train-set mean) -- expected given only 79
training windows from 2 subjects. MSE, again, barely distinguishes the
three models (11.10-11.38, a ~3% spread) while R^2 shows a nearly 5x gap
between the best and worst model -- the same MSE-compresses-real-
differences pattern found in every other dataset this session.

## Root cause of the very large negative R^2s (checked, not assumed)

Traced one channel (L semitendinosus, "L_ST") in the test subject (S4):
train-set (S2, S3) mean values for this channel are ~1.3-2.2e-5, but S4's
mean is 3.57e-4 and max is 1.06e-3 -- roughly 15-25x higher. This is a
real, well-documented property of surface EMG (raw amplitude is highly
subject- and electrode-placement-dependent; per-subject normalization is
standard practice in EMG research, not applied here to keep this
directly comparable to how the simulated data was scaled) -- not a bug in
this pipeline. Re-computed R^2 excluding that one channel: the numbers
stay catastrophic (still all $R^2 \ll 0$), confirming the poor
generalization isn't solely an artifact of that one channel -- 79
training windows from 2 subjects is genuinely too little data for any of
these models to generalize to unseen inertial/amplitude scales.

## Interpretation

**What replicates:** RTGaussianRBM (fixed variance) is, once again,
clearly the worst model by R^2 (median -37 to -41, 4-5x worse than the
other two) -- consistent in direction with all three simulated datasets
tested earlier (walk_1000, reach_fixed, reach_random_1000). This is the
fourth independent dataset in which the fixed-variance Gaussian model is
the R^2 loser despite being tied or ahead on raw MSE.

**What doesn't resolve here:** the Bernoulli-vs-Variance ordering, which
was consistently "Bernoulli best" on every simulated dataset, is
inconclusive on this real data (variance is nominally worse than
Bernoulli here, a reversal, but both are so deep in negative-R^2
territory with only 79 training windows that this difference is not
trustworthy either way).

**Overall:** this is a genuine but modest real-data check. It does not
by itself prove the sim-derived MSE-vs-R^2 finding is universal, but it
is one more independent piece of evidence -- on real human EMG, not
simulation -- that raw MSE and R^2 can disagree sharply for these model
classes, and that RTGaussianRBM (fixed variance) specifically pays the
largest R^2 price for its MSE-optimized, near-constant reconstruction
behavior. A much larger real-data run (fetching the full dataset outside
this sandbox's network constraints, more subjects, per-subject
normalization) is the natural follow-up and is flagged as an open item
below.

## Open items for Nick

1. ~~Full-scale version needed~~ -- done, see the update at the top of
   this note (57 subjects, full IMU joint-kinematics channels, subject-
   level train/val/test split). This is the number to use going forward.
2. The Bernoulli-vs-Variance ordering is still genuinely mixed at full
   scale: Bernoulli has the best median R^2, Variance has the best test
   MSE and best frac-R^2<0. Not a data-size artifact this time (14k+
   training windows) -- worth a call on which summary statistic the
   paper should lead with, since they don't agree on a winner.
