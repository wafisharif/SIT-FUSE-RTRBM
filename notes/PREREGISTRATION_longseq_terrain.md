# Pre-registration 2: longer sequences (H5, H6) and held-out terrain levels (H7)

Written 2026-10-27 after the T=30 Camargo study (notes/RESULTS_camargo.md), before any T>30 model was trained or evaluated. Only a timing smoke test (one canon run, T=60, seed 1, not evaluated) exists. Same data, subjects (AB06-AB14), splits, filters, probes, learning rate (0.3, no retuning), 64 hidden units, 30 epochs, batch 32 and Holm/bootstrap rules as notes/PREREGISTRATION_camargo.md.

## Design changes for T>30 (fixed now)
- Window length T in {60, 120, 240} frames (1, 2, 4 s at 60 Hz). T=30 results are taken from the earlier study (not re-run).
- Training data amount is held constant in frames: the per-(subject, mode) window cap is 400*30/T (200, 100, 50). Otherwise longer windows would give the models more data.
- Static/artifact filters unchanged, applied per window. "Steady" and "transition" labels use the same rules at the longer length, so a transition window is any window containing a transition label (rarer steady windows at long T are expected and reported).
- Seeds: splits 1-6 for every T (fixed in advance to bound compute). No seeds are added or dropped after looking at results.
- Models: canon, canon_wp1, w0, statfeat, pca_win, gru_ae. All hyperparameters as before.

## Hypotheses
- **H5 (recurrence grows with window length).** canon_wp1 minus w0 on H1 balanced accuracy, for each T and each probe (linear, random forest). Accepted if, after Holm over the 6 tests (3 T x 2 probes), at least one contrast is positive with p<0.05 AND the mean difference at T=240 exceeds the mean difference at T=60 (paired over splits). Otherwise not supported. The transition-detection probe is reported as secondary (no acceptance role).
- **H6 (RBM vs baselines with window length; descriptive-confirmatory).** At each T, canon vs gru_ae and canon vs pca_win on H1 random-forest balanced accuracy, Holm over 6 contrasts. Accepted if canon beats pca_win at all three T and gru_ae at no fewer than two T. Result of canon vs statfeat is reported, not required.
- **H7 (held-out terrain levels, T=30 embeddings, 10 splits).** Within-direction ridge probes are trained only on ramp inclines {1,2,5,6} (stair heights {1,4}) from training subjects and tested on test-subject windows of the held-out levels (ramp {3,4}, stair {2,3}). Metric: Spearman correlation between prediction and level within each direction, averaged over directions. Accepted per target if the best RBM encoder beats the best learned baseline (pca_frame, pca_win, mlp_ae, gru_ae) with Holm over the 2 targets. The summary-statistics baseline is reported but not required.

## Rules
- No tuning or model changes after any T>30 result. If a job diverges it is reported as such, not silently replaced.
- All outcomes reported, including negatives. Set S (IMU) and the AB15-AB30 replication remain unrun and are listed as such.
