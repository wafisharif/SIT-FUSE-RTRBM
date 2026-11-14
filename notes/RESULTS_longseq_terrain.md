# Results: longer sequences (H5, H6) and held-out terrain levels (H7)

Protocol: notes/PREREGISTRATION_longseq_terrain.md (written before any T>30 result). Code: experiments/camargo/cm_longseq.py, cm_h56.py, cm_h7.py. Raw: longseq_metrics.json, h7.json. All 108 long-window jobs completed (T = 60/120/240, 6 models, splits 1-6), none diverged. T=30 columns use splits 1-6 for like-for-like comparison. Set S and AB15-AB30 replication were not run.

## H5: does recurrence (canon_wp1 - w0) help more at longer windows? NOT SUPPORTED
H1 balanced accuracy difference (mean over 6 splits, bootstrap CI, Holm over 6 tests):

| T | RF diff [95% CI] | Holm p | linear diff | Holm p |
|---|---|---|---|---|
| 60 | +.010 [-.011,+.030] | 1.0 | +.030 [-.002,+.064] | .90 |
| 120 | +.043 [+.009,+.077] | .48 | +.017 | 1.0 |
| 240 | +.041 [+.002,+.102] | .92 | +.030 | 1.0 |

No contrast survives correction; the T=240 minus T=60 trend is not significant (RF +.031, p .35; linear .000). Exploratory, not pre-registered: the point estimate is positive in all six cells (about +.01 to +.04), which is consistent with a small recurrence benefit, but the study is not powered to confirm it (6 splits) and the transition-detection secondary probe shows nothing consistent. Do not claim a recurrence effect from this.

## H6: RBM vs baselines across window length. NOT SUPPORTED
Rule needed canon > pca_win at all three T and canon > gru_ae at two or more T (RF, Holm over 6).

| T | canon - pca_win (Holm p) | canon - gru_ae (Holm p) | canon - statfeat (info) |
|---|---|---|---|
| 60 | +.140 (.011) | +.084 (.012) | -.076 |
| 120 | +.212 (.011) | +.029 (.58) | -.061 |
| 240 | +.059 (.58) | -.045 (.58) | -.011 |

The RBM advantage holds at T=60 (both baselines) and over PCA at T=120, then disappears at T=240.

## Caveat that limits every T=240 claim
Training data was held at constant total frames, so T=240 leaves about 50 windows per (subject, mode) and only about 460 steady test windows per split (vs about 2,900 at T=60). RF balanced accuracy collapses for every method at T=240 (canon .39, statfeat .40, gru_ae .44, versus .25 for chance in 4 classes), and transition detection sits at exactly .500 for all models. This looks like probe data starvation as well as model behaviour; the design does not separate the two. Overlapping windows or a probe trained on more windows would be needed, and would have to be pre-registered as a new study.

## H7: held-out terrain levels (T=30, 10 splits). NOT SUPPORTED
Probes trained on ramp inclines {1,2,5,6} / stair heights {1,4}, tested on unseen levels {3,4} / {2,3}.
- incline: canon .545 vs best baseline gru_ae .503, +.042 [-.005,+.085], raw p .118, Holm .118.
- stair height: canon .581 vs gru_ae .519, +.062 [+.018,+.105], raw p .031, Holm .061 (borderline, misses the .05 rule).
- Summary statistics: incline .547 (tie), height .462 (canon better by +.119, raw p .027, not required by the rule).
Direction of effect favours the RBM (canon is the best encoder on both targets), but the rule is not met.

## Honest overall picture (T=30 study + this one)
- Accepted: H1 (mode classification, RF probe) and H3 (free-energy novelty detection) at T=30.
- Not supported: H2, H4, H5, H6, H7. The RBM is consistently a good encoder (often best of the learned ones) but rarely wins decisively, and the summary-statistics baseline stays hard to beat.
- Recurrence: three separate tests (H4, H5, earlier gait studies) show no corrected-significant benefit.
- Publishable framing: a careful negative/qualified result on recurrence plus the free-energy novelty finding, not "RBM beats everything".
