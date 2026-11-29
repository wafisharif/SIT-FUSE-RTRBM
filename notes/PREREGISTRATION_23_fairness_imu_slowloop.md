# Pre-registration 23: fair multi-channel oscillator baselines, an IMU-only estimator, and slower loops (Camargo)

Written 2026-11-28, after RESULTS_22 and before any quantity below was computed.

**Disclosure.** The confirmation subjects AB15–AB30 have now been used in batches 13, 21 and 22, so the tests here are secondary. The clean test of the frozen estimator X is the external Gregg-lab dataset, which gets its own pre-registration (24). The data have been requested and are not yet on disk.

**Fixed everywhere:**
- the batch 21 and 22 scoring rules: right-leg phase, every 5th frame, t ≥ 120, decision groups LG, RA, RD, SA, SD and TR
- the same 10 splits
- sign-and-offset calibration
- subject bootstrap (10,000 resamples) and two-sided sign-flip test (100,000)
- Holm within each part at α = .05

A contrast is supported only if its Holm p < .05 and its CI lies on the predicted side.

## Part A: is the estimator's advantage only because it sees 14 channels? (fairness)
X sees 14 joint angles; batch 21's oscillator saw one. Part A gives the oscillator all 14.

**AO-chan_j.** The adaptive oscillator, with batch 21's frozen gains (τ_ω = 4, τ_α = 2), runs on each of the 14 P channels separately.
- Each channel is standardised with the pooled mean and SD of AB06–AB14 (all frames).
- Each channel gets its own sign and offset, fit on the pooled development frames.

**Two multi-channel baselines:**
- **AO-best:** the single channel with the lowest development overall error, chosen on AB06–AB14 and frozen before any confirmation number.
- **AO-fused:** the circular mean of the 14 calibrated channel phases, equally weighted.

**X** is batch 22's frozen estimator: per-subject values averaged over the 10 splits, read from `ph22/conf_s*.json`.

**Hypotheses** (AB15–AB30, Holm over 4):
- A1: X < AO-best overall
- A2: X < AO-fused overall
- A3: X < AO-best at SD
- A4: X < AO-fused at SD

**Reported:** every channel's AO error, all groups.

## Part B: an IMU-only estimator (wearable sensors)
**Input IMU24:** the 24 Camargo IMU channels (foot, shank, thigh and trunk, right side; accelerometer and gyroscope).
- Standardisation: the IMU part of each split's `get_split(seed, "S")` training scaler.
- New RTRBMs: canon_wp1 and w0 on IMU24, with the exact batch 22 R3 recipe (`cm_ph22_train.py` settings, per-epoch reseeding), 10 splits. A diverged split is reported and dropped.

**Pipeline:** batch 22's frozen pipeline (jPCA plane, PLL with ω_n = 2, calibration), no re-selection.
- **X-IMU:** RTRBM features
- **LIN-IMU:** raw frame plus difference
- **X-IMU-w0:** reported only

**Comparators:**
- **AO-hip** (batch 21, frozen), which uses the motion-capture hip angle. This is a demanding comparison for a sensors-only method.
- **AO-thigh-gyro:** AO on the standardised `thigh_Gyro_Z` signal, frozen gains, calibrated on development subjects. Reported only.

**Development check first** (AB06–AB14 held-out subjects, as in batch 22): reported. Part B's confirmation runs regardless of the development result, and the hypotheses below are fixed now.

**Hypotheses** (AB15–AB30, Holm over 3):
- B1: X-IMU < AO-hip overall
- B2: X-IMU < AO-hip at SD
- B3: X-IMU < LIN-IMU overall

## Part C: slower loops (reported only, no decisions)
X with ω_n ∈ {0.5, 1} rad/s, otherwise frozen (P14, canon_wp1, jPCA, unweighted). Reported on development and on confirmation subjects, to show whether ω_n = 2 at the grid edge left accuracy unused. Nothing here changes the frozen X.

## Rules
- No change to channels, gains, recipes or hypotheses after a confirmation number is seen.
- All seven hypotheses are reported.
- Code-path checks may run on development subjects only.
