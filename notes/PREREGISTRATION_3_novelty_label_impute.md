# Pre-registration 3: subtle novelty (E1), label efficiency (E3), imputation (E2)

Written 2026-10-27, before any of these specific quantities were computed. Data/splits/filters/models as in PREREGISTRATION_camargo.md (AB06-AB14, input set P, T=30, splits 1-10, trained models in runs/P_all and runs/P_lt, no retraining of encoders for E1/E3). Known prior outcomes: free energy tied the MLP/GRU autoencoders on level-vs-ramp/stair AUROC; the RBM beat PCA/AEs on mode accuracy under RF only. Per-level AUROC, label-fraction curves and imputation errors had not been computed.

## E1. Subtle novelty (H8)
Scores from runs/P_lt (trained on treadmill + levelground only), test subjects, normal = steady levelground windows. Novel = steady windows of the LOWEST ramp incline (index 1, both directions pooled) and LOWEST stair height (index 1, both directions pooled) separately.
- Accepted per target if free energy AUROC exceeds the best of {mlp_ae, gru_ae, mahal_frame} AUROC, Holm over 2 targets x 3 baselines = 6 contrasts, paired over 10 splits. Reported but not required: other baselines, other levels.

## E3. Label efficiency (H9)
Embeddings from runs/P_all (10 splits). Probe training labels are a stratified random fraction f in {1%, 5%, 20%} of the training subjects' steady windows (at least 2 windows per class kept), 5 independent draws per split averaged; test set unchanged. Probes: linear and RF as before.
- Primary encoder fixed in advance: canon (no best-of selection). Accepted if canon beats each of {pca_frame, pca_win, mlp_ae, gru_ae} balanced accuracy at f=5% under the RF probe, Holm over 4 contrasts. f=1%, 20%, linear probe and statfeat are reported, not required. Secondary descriptive: slope of accuracy vs log(f).

## E2. Imputation (H10)
Test-subject steady windows. Two corruption types applied with a fixed RNG: (a) frame dropout: 30% of frames removed (all channels) at random; (b) channel dropout: 3 of 14 channels removed for the whole window. Metric: RMSE on masked entries in standardized units.
- RBM: canon model from runs/P_all, mean-field imputation (observed entries clamped, masked entries initialized at 0, 5 alternations of hidden inference and visible mean per time step, recurrent state propagated).
- Baselines: per-channel mean (0), linear interpolation over time (frame dropout only), Gaussian conditional expectation (training covariance, per-frame), and a masking-trained MLP autoencoder (flattened window + mask input, same hidden width 64, 30 epochs, trained on the same training windows with random masks of both types).
- Accepted per corruption type if the RBM RMSE is lower than every non-trivial baseline (Gaussian conditional, masked MLP-AE, and for frames also linear interpolation), Holm over 2 types x 3 baselines (frame) / 2 baselines (channel) = 5 contrasts. Downstream mode accuracy on imputed windows is secondary.
- Expected to be hard: Gaussian conditional and the masked AE are strong; a negative result is a real possibility.

## Rules
Same as before: no tuning after any result; negatives reported; any deviation listed as an addendum. Replication on AB15-AB30 and input set S remain separate pre-declared steps; they need data not available in this sandbox (download script must be run locally) and are not claimed.

## Addendum 3A (before any E2 number was computed)
The "Gaussian conditional" baseline uses the full flattened window (T x 14 = 420 dims; training covariance with ridge 1e-2 on the diagonal) rather than a per-frame covariance, because a per-frame model cannot impute a fully dropped frame. This is a stronger baseline than the one originally written. E2 uses 1000 randomly chosen (fixed RNG) steady test windows per split. The downstream-accuracy secondary analysis of E2 is not run.
