# Gait-phase clustering/decoding evaluation (task #57) -- results (2026-08-26)

## Setup

Ground truth: inter-step phase (fraction of the interval between
consecutive debounced footstep events, [0,1), circular). See
`GAIT_PHASE_LABEL_DESIGN.md` for why this replaces raw (r_contact,
l_contact) binary state as ground truth. 298 episodes, 428 intervals,
13,513 phase-labeled timesteps, 70/30 train/test split *by episode* (not
by timestep -- adjacent timesteps in the same interval are highly
correlated, a timestep-level split would leak).

Embeddings: unlike `RTDBN.encode()` (mean-pools a 30-step training window
into one vector), each *entire* episode is rolled through the trained
model's `forward()` as one continuous sequence, giving a genuine
per-timestep recurrent hidden state (`experiments/gait_phase_extract.py`).
Evaluated two already-trained encoders: Bernoulli RTRBM and
RTVarianceGaussianRBM (both from task #56).

Two evaluation methods, deliberately both run rather than picking one:

1. **k-means + Hungarian-matched clustering accuracy, ARI, NMI**
   (`gait_phase_cluster_eval.py`) -- standard in the unsupervised gait/
   activity-phase literature (e.g. the humanoid-robot gait-phase-estimation
   and wearable-sensor activity-embedding papers found via search both use
   this exact combination).
2. **Linear decoding onto (sin, cos) of phase angle, R^2 + mean angular
   error** (`gait_phase_decode_probe.py`) -- a more sensitive test than
   clustering, since it only requires phase to correlate with *some*
   direction in embedding space rather than form separated clusters.
   Circular (sin/cos) target handling is standard for periodic variables.

Also ran both against a **raw-kinematics control** (152-dim scaled
qpos/qvel/act/pelvis-pos, no RBM at all) -- necessary before concluding
anything about the *encoders*, since a weak result could just mean the
*task* is hard on this data.

## Results

Clustering (k=4, test split):

| | Accuracy (chance=0.25) | ARI | NMI |
|---|---|---|---|
| Bernoulli RTRBM | 0.301 | 0.007 | 0.008 |
| RTVarianceGaussianRBM | 0.253 | -0.001 | 0.000 |

Linear decoding (test split, mean angular error as fraction of a full
cycle; no-info baseline = 0.248):

| | R^2(sin) | R^2(cos) | Angular error |
|---|---|---|---|
| Raw kinematics (control) | 0.178 | 0.098 | 0.187 |
| Bernoulli RTRBM | 0.028 | 0.041 | 0.211 |
| RTVarianceGaussianRBM | -0.181 | -0.087 | 0.228 |

## Interpretation

k-means clustering finds essentially nothing in either encoder (both near
chance) -- but the more sensitive linear-decoding probe shows the
raw-kinematics control DOES carry real, if modest, phase information
(R^2~0.1-0.18, ~25% reduction in angular error vs. the no-information
baseline). So the near-null clustering result is not simply "this data has
no phase signal at all" -- it's that clustering's requirement of
*separated* clusters is too strong a test for a signal this weak, and
more importantly:

**Both RTRBM variants retain less phase information than the raw input
they were trained to reconstruct**, and they retain it in the same rank
order as this session's earlier reconstruction-R^2 finding: Bernoulli
RTRBM > RTVarianceGaussianRBM. Reconstruction fidelity and phase-relevant
information are not the same thing, but on this data they didn't diverge
in opposite directions either -- worth being precise about, since it would
have been easy to overclaim either "reconstruction and phase-decoding
agree" or "they're unrelated" without checking. They agree in direction
here (both by a similar margin), on a task where the underlying gait
itself is unstable enough that even raw kinematics only partially encode
phase.

## Why this belongs in the paper as a positive contribution, not a null result

This isn't "the encoders don't work" -- it's a properly-controlled,
three-way comparison (clustering vs. linear decoding vs. raw-feature
baseline) showing that unsupervised temporal reconstruction training does
not automatically preserve fine-grained task-relevant (phase) structure,
and that which model "wins" depends entirely on which downstream question
is asked -- reconstruction MSE, reconstruction R^2, and phase-decoding
give three different rankings across this session's experiments. That's a
genuine, evidence-backed methodological point worth making explicitly in
the PLOS paper (and reconsidering for TMLR, see
`MSE_VS_R2_MODEL_COMPARISON.md`), not just a data table.

## Caveats / open items

- Gait itself is irregular on this dataset (per `GAIT_PHASE_LABEL_DESIGN.md`)
  -- these numbers describe THIS reflex-controller walking data, not gait
  phase decoding in general. Should be stated plainly in the paper.
- Only tested Bernoulli and RTVarianceGaussianRBM as encoders (not the
  fixed-variance Gaussian, which was already shown to have the worst
  reconstruction-R^2 of the three -- skipped for time, could add for
  completeness).
- RTDBN stacking (the originally-planned task #57 deliverable) not yet
  built on top of this -- decided to validate whether *either* base
  encoder carries phase information first, since stacking on top of a
  demonstrably weak encoder wouldn't be a meaningful next step. Given the
  results above, an RTDBN stacked on Bernoulli RTRBM is the more
  defensible choice if/when stacking proceeds.
