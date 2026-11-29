# Pre-registration 24: external validation on the Gregg-lab dataset (Reznick et al. 2021)

Written 2026-11-28, **before the data were downloaded**. No file from this dataset had been opened.

The dataset structure below comes from the authors' README (figshare 14125814) and the data paper (arXiv 2108.12307). Wherever the README leaves something mechanical open, it is fixed in an amendment before any phase error is computed. Such details include exact variable names and how stair trials are segmented.

## Why
The Camargo confirmation subjects inspired the hypotheses and have been reused across several batches. This is the first test on people the method has never seen, recorded in another lab with another joint-angle model (Vicon Plug-in Gait instead of OpenSim). It covers:
- treadmill walking at inclines from −10° to +10°, with speed changes
- stairs at four inclines, including walk-to-stair and stair-to-walk transitions

## What is frozen (from batches 21–23; nothing is re-selected)
- **Estimator X:**
  - canon_wp1 RTRBM: 64 hidden units, 30 epochs with σ frozen for 15, lr 0.3, W′ lr ×1, batch 32, T = 30, gradient clip 1, sampled negative particle, per-epoch reseed
  - jPCA plane (6 PCs)
  - PLL with ω_n = 2 rad/s and ζ = 0.707, unweighted
  - sign-and-offset calibration
- **Comparators:**
  - **AO-hip:** τ_ω = 4 s, τ_α = 2 s, on the right hip flexion angle
  - **AO-fused:** the circular mean of per-channel AOs, as in batch 23 Part A
  - **LIN:** the same plane-plus-PLL pipeline on the standardised frame plus first difference
  - **X-w0:** X with W′ = 0
- **Scoring:**
  - 60 Hz (the 100 Hz data are resampled with `resample_poly(3, 5)`)
  - every 5th frame, t ≥ 120 frames
  - right-leg phase
  - mean circular error in % of the gait cycle

## Data used
- **Streaming.mat:** participants AB01–AB10, ambulation modes `Tread` and `Stair`.
  - `Run`, `Wtr` and `Sts` are excluded. Running and sit-to-stand do not appear in the Camargo-defined method.
- **Input channels (G12).** Plug-in Gait angles, 100 Hz, matched as closely as possible to Camargo P14 minus the two subtalar channels, which Plug-in Gait does not provide:
  - pelvis tilt and obliquity, from the right pelvis angles x and y
  - left and right hip x, y and z
  - left and right knee x
  - left and right ankle x
- **Right-leg phase:** from `events.RHS`, linear from 0 to 100 % between consecutive right heel strikes.
  - A frame is valid only inside a stride of 0.4–2.5 s.
  - Frames before the first or after the last RHS of a trial are invalid.
- **Condition groups:**
  - **LG:** `Tread` trial `i0`
  - **RA:** `i5` and `i10` (treadmill incline)
  - **RD:** `d5` and `d10` (treadmill decline). These replace Camargo's overground ramps.
  - **SA, SD, TR:** from `Stair` trials (odd numbers ascent, even descent). Steady stair strides are SA or SD. Walk-to-stair and stair-to-walk strides are TR. Level strides before and after the stairs are reported as LGs, not decision-bearing.
  - The stride-to-task assignment comes from `events.CutPoints`, or from the README's b#/w2s/s#/s2w/a# convention. The exact rule will be fixed in an amendment after inspecting the field structure and before any error is computed.
  - **Fallback**, if strides cannot be assigned: SA and SD = whole ascent and descent trials, and TR is not tested. G3 is then dropped and the Holm family shrinks accordingly.

## Cross-validation
- **5 folds, fixed now:** test pairs (AB01, AB02), (AB03, AB04), (AB05, AB06), (AB07, AB08), (AB09, AB10). The other 8 subjects train.
- **Per fold:**
  1. Standardise with the training subjects' windows.
  2. Train canon_wp1 and w0 RTRBMs on non-overlapping 30-frame windows from the training subjects' Tread and Stair trials, capped at 400 windows per subject per mode (random seed = 1000 + fold).
  3. Fit the jPCA plane on the training subjects' scored decision frames.
  4. Calibrate on their tracked phases.
  5. Score the 2 test subjects.
- AO standardisation and calibration use the training subjects of the same fold.
- Each subject is tested exactly once, so n = 10 subjects.

## Hypotheses (10 subjects; subject bootstrap 95 % CI, 10,000 resamples; two-sided sign-flip test, exact over the 2^10 sign patterns; Holm over 6 at α = .05)
A hypothesis is supported only if its Holm p < .05 and its CI lies on the predicted side.
- **G1:** X < AO-hip overall (decision groups LG, RA, RD, SA, SD, TR pooled)
- **G2:** X < AO-hip at SD
- **G3:** X < AO-hip at TR
- **G4:** X < AO-fused overall
- **G5:** X < LIN overall
- **G6:** X < X-w0 overall (does the recurrent connection help)

**Reported:** all groups, medians, per-fold values, LGs, the left leg, per-channel AOs, and training diagnostics (MSE, σ, divergence).

## Amendment 1 (2026-11-29, after inspecting the file structure and label tables only; no angle-derived quantity or error computed)
**File checks:**
- `Streaming.mat` MD5 = 4a32dc419f6bac1a8a9b39537430f734, matching figshare.
- 10 participants. `Tread` has trials d10, d5, i0, i10 and i5. `Stair` has 40 trials per participant.

**Stride-to-task rule (replaces the open item above):**
- Each stair trial's `events.cutPoints` lists strides with a label (w2s, s1–s3, s2w, a1–a4, b1–b2), a leg (R/L) and start/end frames.
- Only **right-leg** strides are used:
  - w2s and s2w → TR
  - s# → SA or SD
  - a# and b# → LGs (reported only)
- Direction comes from `events.newID`: an "in" prefix means descent. It agrees with the README's odd/even rule in all 400 trials.
- Frames outside a labelled right stride are not scored.
- The labels are present for every participant, so G3 stays in the family.

**Scorable-stride check (from frame indices only):** with t ≥ 120 frames at 60 Hz, every participant keeps 20–36 SA strides, 21–33 SD strides and 32–80 TR strides with at least one scored frame. The "< 3 SD strides" exclusion does not apply.

**Treadmill phase:** from `events.RHS` (1-based 100 Hz frames, so time = (RHS − 1)/100 s). The phase at a 60 Hz frame k (time k/60) is linear between the surrounding right heel strikes, valid only for strides of 0.4–2.5 s.

**Stair phase:** the same rule, using the start and end frames of the labelled right strides.

**Gaps:**
- A 100 Hz frame where any of the seven joint arrays has all three components exactly 0 is a gap. That is 0.7–7.6 % of frames depending on the participant.
- For model input, gap values are linearly interpolated within the trial.
- 60 Hz frames that fall inside a gap longer than 3 samples (100 Hz) are not scored, mirroring the Camargo zero-run rule.

**Missing channels:** two stair trials have no left knee and ankle angles (one each for AB02 and AB06). They are excluded.

**Resampling:** angles go from 100 to 60 Hz with `scipy.signal.resample_poly(·, 3, 5)` after gap interpolation.

**Secondary analysis (reported only):** stair-trial groups scored from t ≥ 0 instead of t ≥ 120. This shows the stair results without the warm-up cut.

## Amendment 2 (2026-11-29, training details left open above; before any model was trained or any error computed)
- **Training windows:** non-overlapping 30-frame windows of the 60 Hz G12 streams. A window is excluded if it:
  - contains a long-gap frame
  - is static: mean over channels of the within-window SD < 1°, the Camargo rule
  - is an artefact: any |angle| > 120° or any frame-to-frame jump > 40°, the Camargo rule
- **Cap:** 400 windows per subject per mode (Tread, Stair), drawn with `RandomState(1000 + fold)`, fold = 1..5.
- **Scaler:** `StandardScaler` fit on the capped training windows.
- **Validation:** the per-epoch reconstruction MSE is logged on a fixed 10 % subsample of the training windows (`RandomState(fold)`). It is logging only and affects nothing.
- **AO:**
  - AO-hip input = right hip flexion (`RHipAngles[0]`), standardised with the pooled mean and SD over all frames of the fold's training subjects.
  - AO-fused does the same for each G12 channel.
  - Calibrations are fit on the training subjects' scored decision frames.
- **Fold-level failure:** a fold whose RTRBM diverges is reported, and its two subjects are dropped from all tests.

## Interpretation (fixed now)
- **G1 supported:** the estimator transfers to unseen people, another lab and another joint-angle model.
- **G1 fails:** the Camargo result does not generalise. That is reported as the main finding.
- **G4 and G5** decide whether the claim is about the RTRBM or only about channel count and the plane-plus-PLL pipeline.
- **G6** decides whether recurrence matters.
- **Known risk.** Stair trials are short: an approach of about 6 ft, 4 steps, then the platform. The t ≥ 120 rule removes their first 2 s, which handicaps both X and the AO, and few stair strides remain. If fewer than 3 SD strides per subject are scorable, G2 is reported but excluded from the family.
