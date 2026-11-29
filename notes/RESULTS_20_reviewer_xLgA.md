# Results 20: learned variance versus recurrence (Reviewer xLgA, point 6)

Executes PREREGISTRATION_20 (+ Amendment 1). 2x2 design: learned or fixed variance (sigma frozen at 1 for all 30 epochs) x recurrent (W' x0.01) or W'=0; everything else identical (class, init seed, lr, schedule, data, splits). 60 new runs (reach seeds 1-10, cohort 1 splits 11-20, cohort 2 splits 1-10). Outputs: `experiments/tmlr_review/out/r20_variance.txt/json`, gates `r20_gates.txt`, verification `r20_verify_part*.txt`.

## Gates and verification
- Gate 1 (amended): with per-epoch seeding, WARM=15 and WARM=30 are bitwise identical for epochs 1-15 and differ from epoch 16 (sigma 0.605 vs 1.000). Every new run equals its stored counterpart at epoch 1. The original "epochs 1-15 equal the stored run" cannot hold because resumed processes draw fresh random numbers (Amendment 1).
- Gates 2-4 on all 60 runs: sigma exactly 1.0 every epoch and in the final model; W' exactly 0 in fv_w0 and non-zero in fv; 30 epochs, none diverged, warm=30, lr and window counts as stored. Gate 6: reach probe R^2 recomputed from embeddings equals result.json (<= 1.2e-7); stored canon / W'=0 values reproduce the paper.
- Independent verification (rv_r20_verify.py, no shared code): 256 checks passed. Embeddings recomputed from saved models (8 runs), all 80 gait probes refit, all gait contrasts (exact sign-flip enumeration for cohort 2, other seeds), reach contrasts (independent episode bootstrap), reconstruction. Same significance decision everywhere. Reach means agree to ~1e-8 (float32 summation order; tolerance 1e-6).

## Results (learned minus fixed variance = V; recurrence = R; subject- or episode-level, Holm per contrast family)

Probe means (split-level):

| | canon (learned, rec.) | w0 (learned, no rec.) | fv (fixed, rec.) | fv_w0 (fixed, no rec.) |
|---|---|---|---|---|
| Reach episode progress R^2 | 0.786 | 0.779 | 0.751 | 0.743 |
| Reach reach trend R^2 | 0.365 | 0.376 | 0.411 | 0.399 |
| Reach joint speed R^2 | 0.790 | 0.825 | 0.915 | 0.909 |
| Reach test MSE | 539 | 538 | 724 | 730 |
| Reach median R^2 (recon.) | 0.608 | 0.615 | 0.423 | 0.415 |
| C1 linear | 0.496 | 0.470 | 0.532 | 0.518 |
| C1 random forest | 0.542 | 0.515 | 0.508 | 0.514 |
| C2 linear | 0.554 | 0.518 | 0.520 | 0.501 |
| C2 random forest | 0.602 | 0.591 | 0.461 | 0.492 |

Contrasts:
- Reach, V1 (canon - fv): progress +0.036 [+0.016, +0.054] Holm 0.0006; reach trend -0.046 [-0.093, -0.002] Holm 0.042; joint speed -0.125 [-0.173, -0.095] Holm 0.0003. V0 (w0 - fv_w0): progress +0.036 Holm 0.025; reach trend -0.023 n.s.; speed -0.085 Holm 0.0003. Reconstruction: learned variance much better (test MSE -184 [-196, -173]; median R^2 +0.185).
- Reach, R1 (fv - fv_w0): no probe significant (progress +0.008 Holm 0.12, reach trend +0.012 Holm 0.30, speed +0.006 Holm 0.12); test MSE -6.2 [-11.4, -0.3], median R^2 +0.008 [+0.001, +0.018].
- C1, V1: linear -0.037 [-0.069, -0.007] Holm 0.025 (fixed better); RF +0.039 [+0.018, +0.060] Holm 0.0013 (learned better). V0: linear -0.050 Holm 0.006 (fixed better); RF +0.008 n.s. R1: linear +0.022 n.s., RF -0.005 n.s. Interaction (descriptive): RF +0.031 [+0.004, +0.056].
- C2, V1: RF +0.129 [+0.078, +0.185] Holm 0.0018 (all 11 subjects positive); linear +0.037 n.s. V0: RF +0.089 Holm 0.033; linear n.s. R1: n.s. (linear +0.011, RF -0.039).
- Fixed-variance models vs learned baselines (descriptive): C1 RF, fv beats frame PCA, MLP-AE, GRU-AE (Holm <= 0.033) and ties window PCA (+0.001); C2 RF, fv is worse than window PCA (-0.095, Holm 0.007) and beats no baseline. Linear: fv beats window PCA in C1 (Holm 0.004) and three baselines in C2.
- Gait reconstruction: learned variance far better (C1 test MSE -274, C2 -133); recurrence under fixed variance improves C2 reconstruction (test MSE -47.7, median R^2 +0.052) and not C1 (n.s.).

## Reading (pre-registered rules)
1. Recurrence: no probe improves with recurrence under fixed variance either (R1 n.s. on every probe in all three datasets). Small reconstruction gains with fixed variance on reach and cohort 2.
2. Learned variance improves reconstruction everywhere, reach episode progress, and random-forest gait accuracy (C1 with recurrence; C2 with and without). It does not improve everything: fixed variance gives better reach joint-speed (both) and reach-trend (with recurrence) probes and a better cohort-1 linear probe (both).
3. The random-forest advantage of the RTRBM over the learned baselines on gait depends on the learned variance: with fixed variance it disappears against window PCA in cohort 1 (+0.001) and reverses in cohort 2 (-0.095).

## Caveat (must accompany any use of these results)
The fixed-variance runs use the learning rates selected for the learned-variance models (reach 1.0, C1 0.1, C2 0.3), by design (one factor changed). The paper's separate fixed-variance reach model, whose learning rate was tuned for it (0.3), reaches median R^2 0.57, against 0.42 here. The reconstruction gap measured here (+0.19 median R^2 on reach) therefore overstates the effect of learning the variance under separately tuned settings (+0.04 in the paper's model comparison). The probe results were not tuned for either model.
