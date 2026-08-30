# Anomalous-segment flagging evaluation -- results (2026-08-26)

1. **walk_1000**: final 5 timesteps of each test episode = "anomalous"
   (the walker falls; documented in `generate_walk_data.py`), vs. a clean
   mid-episode window = "normal" (first 5 timesteps of every episode
   excluded from both classes).
2. **reach_random_1000**: the 221 episodes that terminate at exactly 3
   timesteps (source-code-verified `far_th` early termination, see
   `notes/REACH_RANDOM_DATA_GENERATION.md`) = "anomalous", vs. 589
   held-out full-151-step episodes = "normal".

## Results

| | walk_1000 (fall detection) | reach_random_1000 (unreachable-target detection) |
|---|---|---|
| Bernoulli RTRBM | 0.585 | 0.626 |
| RTGaussianRBM (fixed, corrected) | **0.659** | 0.618 |
| RTVarianceGaussianRBM | 0.586 | **0.640** |

All three models beat chance (0.5) on both tasks, but none is a strong
detector (max 0.66).

## Interpretation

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
