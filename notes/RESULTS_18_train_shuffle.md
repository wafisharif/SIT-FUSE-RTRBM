# Results 18: frame-shuffled TRAINING control, cohort 1 (pre-registration: notes/PREREGISTRATION_18_train_shuffle.md)

Runs: experiments/tmlr_review/runs/c1/canon_wp1_s{11..20}_ftshuf (rv_gait_train.py with FRAME_SHUF_TRAIN=1). Analysis: experiments/tmlr_review/rv_train_shuffle_analysis.py -> out/train_shuffle.txt/json. Nothing in the paper was changed.

Gates: (1) with the shuffle off the modified script reproduces the stored epoch-1 validation MSE of canon_wp1 split 11 bit for bit (1291.3092041015625); (2) the shuffle is a true within-window permutation (sorted frames identical, 100% of windows reordered; asserted in every run); every run's epoch-1 val MSE differs from the ordered run, confirming the shuffle was active on all 10 splits; (3) all 10 runs finished 30 epochs, none diverged, lr 0.1, W' multiplier 1. Caveat (same as the original runs): runs interrupted at the tool time limit resume from per-epoch checkpoints, which is not bit-identical to an uninterrupted run.

| Model (cohort 1, splits 11-20) | RF | linear | val MSE | test MSE |
|---|---|---|---|---|
| ordered-trained RTRBM (paper) | 0.577 | 0.514 | 1323 | 1564 |
| frame-shuffle-trained RTRBM | 0.559 | 0.494 | 1317 | 1595 |
| W'=0 | 0.515 | 0.470 | 1293 | 1578 |

Primary (subject level, 48 subjects, Holm over 2): ordered minus shuffle-trained RF +0.025, 95% CI [+0.003, +0.047], perm p = 0.032, Holm p = 0.064; linear +0.024 [-0.000, +0.046], perm p = 0.053, Holm p = 0.064. Pre-registered decision: NOT supported (Holm p > 0.05). Independent recomputation (different RNG, also t-test/Wilcoxon) agrees: RF t p = 0.032, Wilcoxon p = 0.059; linear t p = 0.053, Wilcoxon p = 0.032.

Secondary (descriptive): shuffle-trained minus W'=0: RF +0.036 [+0.006, +0.065] (p = 0.024), linear +0.031 [+0.004, +0.058] (p = 0.032). Shuffled training removes 41% (RF) / 43% (linear) of the ordered-vs-W'=0 gain.

Reading: training on frame-shuffled windows lowers accuracy by about 0.025 in both probes, in the direction of a benefit from temporal order learned during training, but the effect does not pass the pre-registered threshold (Holm p = 0.064). More than half of the recurrence gain remains without any frame order in training, so most of the cohort-1 gain is not explained by temporal order.
