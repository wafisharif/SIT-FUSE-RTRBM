# Pre-registration: terrain study on Camargo et al. (2021)

Written before any data was opened. Data: Camargo, Ramanathan, Flanagan, Young, J. Biomech. 2021 (CC BY 4.0), 22 able-bodied adults; modes treadmill (28 speeds), levelground (3 speeds), ramp (6 inclines, ascent/descent), stair (4 heights, ascent/descent). Subject set for this study: AB06-AB14 (9 subjects, Mendeley part 1). Tables used: `ik` (200 Hz joint kinematics), `imu` (200 Hz), `conditions` (1000 Hz mode and terrain labels), `gcLeft/gcRight` (gait-cycle segmentation, not model input). Labels are never used in training.

## Prior evidence (so expectations are on record)
From earlier pre-registered studies on other data (notes/EXPLORATION_usefulness.md): RBM-family embeddings beat PCA/AE baselines under a random-forest probe and for magnitude-type targets; recurrence (W') has not replicated as useful; free-energy anomaly detection lost to simple baselines (AR(5), Mahalanobis, PCA). H1 and H2 have positive precedent; H3 and H4 are expected to be hard and are reported either way.

## Fixed design
- Subject-level splits only: 10 random splits (seeds 1-10), 5 train / 2 validation / 2 test subjects. No subject appears in two partitions.
- Preprocessing: resample to 60 Hz, StandardScaler fit on training subjects, non-overlapping windows of T=30 frames cut inside a single trial (no window crosses a trial boundary). Windows that span a mode label change are flagged "transition" and excluded from H1/H2/H3.
- Input sets (both reported, neither dropped after seeing results): P = `ik` joint angles (angle channels only, translations excluded); S = P plus `imu`. P is primary.
- Encoders: canon, canon_wp1, w0 (as in Studies D/E), RTDBN not used. Learning rate and hidden size chosen mechanically by validation reconstruction MSE on training-split validation subjects, before looking at any test result.
- Baselines (same split, scaler, window): per-channel summary statistics (mean/std/min/max), pca_frame, pca_win, MLP autoencoder, GRU autoencoder; AR(5) error and difference-Mahalanobis for H3.
- Statistics: paired bootstrap CIs over splits, Holm correction within each hypothesis family, as in Studies D/E.

## Hypotheses
- **H1 (structure).** Four-way mode probe (treadmill/levelground/ramp/stair), balanced accuracy on held-out subjects. Accepted if the best RBM-family encoder beats every baseline except the summary-statistics baseline with Holm p<0.05 under the random-forest probe. The summary-statistics comparison is reported but not required, given the gait result in the TMLR paper.
- **H2 (graded condition).** Ridge probe R2 on held-out subjects for treadmill speed, ramp incline, stair height. Accepted per target if the best RBM encoder beats the best learned baseline (Holm over 3 targets).
- **H3 (novelty).** Encoder trained on levelground + treadmill only. AUROC for scoring held-out levelground windows versus ramp and stair windows, by free energy. Accepted if free-energy AUROC beats AR(5), difference-Mahalanobis and pca_win, with the AUROC-versus-incline trend reported as dose-response. Expected to fail; a trivial ramp-versus-level separation is not a success.
- **H4 (recurrence).** canon_wp1 versus w0 on H1 balanced accuracy and on mode-change detection in transition windows. Accepted only if both probes and both input sets agree after Holm.

## Addendum A (after opening file structure and label definitions only; no encoder or probe result seen)
- Format: `.mat` MATLAB tables, decoded with `experiments/camargo/convert.py` into per-trial `.npz` (`ik` 20 angle channels after dropping Header and pelvis_tx/ty/tz; `imu` 24 channels interpolated to the `ik` time base; per-frame mode label; treadmill speed interpolated to the `ik` time base).
- Window definition: `ik` and `imu` are resampled 200 Hz to 60 Hz (resample_poly 3/10) inside each trial, non-overlapping T=30 windows (0.5 s, same as the earlier gait cohorts).
- Steady windows (used in H1 to H3): levelground all frames labelled `walk`; ramp all frames `rampascent` or `rampdescent`; stair all frames `stairascent` or `stairdescent`; treadmill speed at least 0.4 m/s with speed range inside the window below 0.05 m/s. Transition windows (H4): any window containing a `-` label (for example `walk-rampascent`). Windows containing idle, stand or turn labels are excluded everywhere.
- Mode label for H1 is the folder name. Direction (ascent/descent) is a secondary target.
- H2 targets: treadmill speed (window mean, ridge R2), ramp incline index 1-6 and stair height index 1-4 from the filename (Spearman correlation of probe prediction, ordinal). The mapping from index to degrees or centimetres is not verified from the files, so no degrees or centimetres are reported; a monotonicity sanity check of mean joint angles against the index is reported.
- Subjects: the plan stays AB06-AB14 with 5/2/2 splits. If only AB06-AB10 are available, the fallback is leave-one-subject-out (5 folds: 3 train, 1 validation, 1 test), and this is stated wherever results are reported.

## Addendum B (written after a pilot RBM run on split seed 11 showed validation MSE about 8x training MSE; no hypothesis outcome seen)
- Cause: OpenSim inverse-kinematics glitches produced joint-angle spikes of 100-390 degrees in a few subjects (for example hip_rotation_r reaching 388 degrees in AB07). A label-free plausibility filter is added: a window is excluded everywhere (training, validation, test, all hypotheses) if any retained channel exceeds 120 degrees in absolute value or changes by more than 40 degrees between consecutive 60 Hz frames. 570 of 56,216 non-static windows (1.0%) are excluded.
- Channels: of the 20 `ik` angle channels, 6 are dropped: pelvis_rotation (heading, wraps around plus or minus 180 degrees and depends on walkway direction), mtp_angle_r/l and the three lumbar channels (constant in the OpenSim model). 14 channels remain for input set P. Set S is P plus 24 IMU channels (38).
- Static windows are those with mean per-channel standard deviation below 1.0 degree (label-free) and are excluded everywhere.
- Training windows per split: random sample of at most 400 non-static windows per (training subject, mode), 8000 windows at most; same cap for validation subjects. Scaler fit on those training windows. All non-static, non-artifact windows of all 9 subjects are embedded for probing and scoring.
- RBM learning rate: chosen once from {0.1, 0.3, 1.0} by validation reconstruction MSE of the canon model on pilot split seed 11 (not one of the evaluation seeds), then used for all RBM variants. Baseline learning rates are the ones fixed in earlier studies (baseline_lrs.json). All models use 64 hidden units, 30 epochs, batch 32.
- Probes follow Studies D/E: standardised embeddings, logistic regression (all labels), random forest (40 trees, every 4th training window), with probe training windows being steady windows of the training subjects only.

## Addendum C (written after the analysis code ran on split seed 1 only, for the first-subject-split sanity check; no multi-seed result seen)
- H1 probes use balanced class weights. Balanced accuracy is the metric.
- H2 incline and height: the signed-index Spearman correlation (ascent positive, descent negative) is reported, but it mostly rewards recognising ascent versus descent (seed 1 gave 0.95 for incline for several encoders). The graded measure for H2 is therefore the within-direction Spearman correlation (separate ridge probes for ascent and descent windows, averaged). The within-direction version is the one used for acceptance; both are reported.
- H4 transition detection: binary probe (transition vs steady windows) restricted to ramp and stair trials, balanced accuracy, linear and random forest.
- H1 selection: acceptance uses the best of the three RBM encoders by mean accuracy, with Holm correction over all 12 contrasts (3 RBM encoders against 4 learned baselines) so that picking the best encoder does not inflate the result.

## Rules
- No tuning after test results. Any deviation is listed as an addendum with its reason, as in earlier studies.
- Failures are reported. A hypothesis not meeting its rule is called not supported.
- The subject set may be extended to AB15-AB30 only as a pre-declared replication, not to rescue a failed result.
