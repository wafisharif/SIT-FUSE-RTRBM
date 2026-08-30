# Anomalous-segment flagging evaluation (task #59) -- results (2026-08-26)

Per the data note: "flag anomalous movement segments" is a listed
post-training evaluation task. Standard approach confirmed via literature
search (reconstruction-error-as-anomaly-score, AUC-ROC against ground
truth is the established methodology for autoencoder/RBM-style models) --
also flags the real risk that reconstruction-based scores can fail to
flag anomalies that happen to reconstruct well, so results were checked
empirically rather than assumed.

Two independently-grounded ground truths, evaluated on held-out episodes
not used for training or the earlier R^2 evaluation:

1. **walk_1000**: final 5 timesteps of each test episode = "anomalous"
   (the walker falls; documented in `generate_walk_data.py`), vs. a clean
   mid-episode window = "normal" (first 5 timesteps of every episode
   excluded from both classes -- see caveat below).
2. **reach_random_1000**: the 221 episodes that terminate at exactly 3
   timesteps (source-code-verified `far_th` early termination, see
   `notes/REACH_RANDOM_DATA_GENERATION.md`) = "anomalous", vs. 589
   held-out full-151-step episodes = "normal".

## A trivial-AUC artifact caught before trusting the reach result

First pass at the reach eval scored anomalous (3-step) episodes by their
whole-trajectory mean error and normal episodes by *their* whole-151-step
mean error -- AUC=1.0000 for all three models. Checked before believing
it: reconstruction error is elevated for the first few timesteps of
*every* episode (recurrent state starts at the generic learned `h0`, not
yet conditioned on this specific trajectory) regardless of whether
anything is actually wrong. A 151-step mean is diluted by ~148 later,
easier timesteps that have nothing to do with the target being
reachable. Confirmed directly: normal episodes' first-3-timesteps-only
error (0.0424) almost exactly matches anomalous episodes' error (0.0428)
-- the "perfect" separation was purely an artifact of averaging over
different window lengths, not real signal.

**Fix:** truncate every episode (both classes) to its first 3 timesteps
before scoring, so the comparison is over the same window length.
Corrected AUCs are 0.62-0.64 -- real, modest signal, not the illusion of
a perfect detector.

## Checked the walk eval for the same class of confound before trusting it

Computed mean reconstruction error by timestep position, both from
episode start and from episode end, across 60 test episodes. Error is
elevated for the first ~5 timesteps of every episode (same `h0`-warmup
effect as above) but flat for the rest, including near the end -- no
general "later timesteps are harder" trend that would inflate a
"final timesteps = anomalous" AUC for free. Excluded the first-5-timestep
settling window from the "normal" class anyway, for a cleaner comparison
rather than relying on this being merely a conservative (not inflating)
bias.

## Results (AUC-ROC, held-out test episodes)

| | walk_1000 (fall detection) | reach_random_1000 (unreachable-target detection) |
|---|---|---|
| Bernoulli RTRBM | 0.585 | 0.626 |
| RTGaussianRBM (fixed, corrected) | **0.659** | 0.618 |
| RTVarianceGaussianRBM | 0.586 | **0.640** |

All three models beat chance (0.5) on both tasks, but none is a strong
detector (max 0.66) -- an honest, not-oversold result.

## Interpretation -- ties together with the R^2 finding, doesn't contradict it

RTGaussianRBM (fixed variance) has the *worst* reconstruction R^2 of the
three models (see `MSE_VS_R2_MODEL_COMPARISON.md`) because it tends
toward a near-constant, "predict roughly the mean" reconstruction. That
exact tendency is plausibly *why* it does best (or competitively) at
anomaly detection here: a model whose baseline prediction is close to
"typical" will show its largest errors precisely when the input is far
from typical -- which is close to the definition of an anomaly. Bernoulli
RTRBM, the best general-purpose reconstructor, is not the best anomaly
detector in either dataset.

This is additional, direct evidence for the paper's central methodological
point (see `CROSS_DATASET_MSE_VS_R2_SUMMARY.md`): different unsupervised
objectives and evaluation axes reward different models, and picking one
model as "the winner" depends entirely on which downstream task is asked.
Reconstruction fidelity, phase-decoding, and anomaly detection have now
each picked a different "winner" across this session's experiments.
