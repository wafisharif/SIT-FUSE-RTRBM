# Pre-registration 6: family of eight (S-set replications of earlier tests, richer readout, arrow of time)

Written 2026-10-28 before any of these quantities were computed. Same data and splits (AB06-AB14, splits 1-10, T=30). Existing models and embeddings in runs/P_all, runs/S_all. This is the sixth batch of tests on this dataset, so the batch is one family: each hypothesis below is decided at Holm-adjusted p < .00625 (= .05/8). Holm is applied within each hypothesis over its stated contrasts. Primary RBM encoder: canon (fixed). New training is not used in this batch.

## S-set versions (input S, joints + IMU) of earlier tests; identical definitions as the P-set versions
- **H9S label efficiency:** RF probe balanced accuracy on mode with 5% of training labels (5 draws per split); canon vs {pca_frame, pca_win, mlp_ae, gru_ae}.
- **H11S complementarity:** concat(canon, statfeat) vs statfeat and vs canon on mode balanced accuracy, linear and RF; all four contrasts must pass.
- **H12S per-subject standardisation:** (a) canon with per-subject standardisation beats each learned baseline with per-subject standardisation (RF mode accuracy); (b) canon's gain from standardisation positive.
- **H13S clustering:** KMeans k=4 ARI vs mode on test-subject steady windows, canon vs the four learned baselines.
- **H14S direction:** ascent vs descent RF balanced accuracy, canon vs the four learned baselines.
- **H17S levelground speed:** slow/normal/fast RF balanced accuracy, canon vs the four learned baselines.

## H19: richer readout of the same trained RBM
Embedding variants computed from the saved canon model (no retraining): (m) time-mean of hidden probabilities (the one used so far, 64 dims), (ms) concat of time-mean and time-std (128 dims). Compare canon-ms vs canon-m on mode balanced accuracy (RF and linear) on input P, and on S. Accepted if canon-ms > canon-m with Holm p < .00625 over 4 contrasts (2 probes x 2 inputs). The learned baselines are not given this readout (they have no comparable hidden-state sequence except gru_ae, noted as a limitation).

## H20: arrow of time (direct test of what recurrence adds)
For each test-subject steady window, the free energy (window_scores 'fe', src/sit_fuse_rtrbm/utils/analysis.py) is computed for the window and for the same window reversed in time. AUROC of the reversed windows' free energy against the forward windows' (unpaired, as in H3). Models: canon_wp1 (recurrence active) vs w0 (W' = 0). Accepted if canon_wp1's AUROC > w0's on both input sets P and S (Holm over 2). A statfeat-like baseline has no time order and is not applicable; AR(5) error under reversal is reported as a positive control and window-PCA error as a negative control (it should be near 0.5).

## Rules
No tuning after results; all eight reported. Replication on AB15-AB30 remains outstanding and untouched by this batch.
