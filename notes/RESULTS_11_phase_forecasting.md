# Results: phase forecasting (PREREGISTRATION_11)

Code: experiments/camargo/cm_fc.py, cm_fc_report.py; raw fc/s1..s10.json; report fc_report.txt; verdicts fc_verdicts.json. The h = 0 targets were verified to reproduce the H21 targets exactly (assert in the code, fc/check.json) on a training split and on the new subjects. Common sample set: windows valid at all five horizons (split 1: 7,779 training windows, 40,535 test windows from the 13 new subjects).

## Results (13 new subjects, 10 splits; phase R^2, ridge on last-step hidden state / window embedding)
Horizon (frames) 0 / 5 / 10 / 20 / 40:
- oracle (true current phase -> future phase): 1.00 / .994 / .973 / .897 / .637
- canon_wp1: .876 / .880 / .871 / .819 / .606
- w0: .846 / .853 / .847 / .800 / .593
- pca_win: .926 / .917 / .901 / .854 / .696
- mlp_ae: .847 / .817 / .771 / .648 / .331
- gru_ae: .844 / .810 / .759 / .618 / .256
- gain canon_wp1 - w0: +.030 / +.027 / +.024 / +.020 / +.014 (CIs exclude 0 up to h = 20; h = 40 [-.001, +.029])

## Pre-registered hypotheses (alpha .0125)
- F1 gain larger at h = 20 than h = 0: NOT SUPPORTED, wrong direction (d = -.010 [-.017, -.004]); the gain shrinks with horizon (Spearman with horizon -.45).
- F2 gain at h = 20 positive: SUPPORTED (+.0195 [+.009, +.031], p = .008).
- F3 canon_wp1 > pca_win at h = 20: NOT SUPPORTED (-.034 [-.041, -.027]); window PCA is better at every horizon.
- F4 canon_wp1 > gru_ae at h = 20: SUPPORTED (+.201 [+.143, +.276], p = .0003).
Secondary (original test subjects): same pattern (F2 and F4 pass; F1 and F3 fail).

## Interpretation
The prediction behind this experiment (recurrence helps more the further ahead you look) is not borne out in absolute R^2. Two things are true: (1) the recurrence benefit persists at forecast horizons up to 333 ms (about a third of a second), and (2) the RBM hidden state holds up for forecasting far better than the autoencoder embeddings, which collapse as the horizon grows (at 333 ms: .82 vs .62-.65), though window PCA is better still.
Exploratory, not pre-registered: the shrinking absolute gain is mostly shrinking headroom. Measured as a fraction of the room between w0 and the true-current-phase oracle, the gain is flat at about 18% for h = 0, 5, 10, 20 (new subjects: .184, .181, .178, .180; CIs about .09-.27). At h = 40 the headroom is about .04 and the ratio is unstable (CI [-.65, +.48]), so nothing is concluded there. The oracle is not a strict ceiling (the hidden state can also carry speed), so this is descriptive only.

## What this does and does not support for the paper
Supported: the recurrence gain is not specific to the present instant; it carries over to forecasting up to about a third of a second ahead, and the RBM hidden state is much better than learned autoencoder embeddings for forecasting phase. Not supported: that recurrence helps relatively more at longer horizons, and that the RBM beats window PCA at phase (current or future).
