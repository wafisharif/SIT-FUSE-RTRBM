# Results 22: unsupervised streaming gait-phase estimator (PREREGISTRATION_22, DEVLOG_22)

**New library component:** `sit_fuse_rtrbm.temporal.phase_estimator`, containing `PlaneProjector`, `PLL` and `UnsupervisedPhaseEstimator`, with 8 tests in `tests/test_phase_estimator.py`. All 153 library tests pass.

**Experiment code** (`experiments/camargo/`):
- `cm_ph22_train.py`, `cm_ph22_dev.py`, `cm_ph22_select.py`
- `cm_ph22_conf.py` (uses the library class)
- `cm_ph22_stream.py`, `cm_ph22_report.py`
- `cm_ph22_verify.py` (25 independent checks, all passing)

Outputs are in `ph22/`.

**Frozen estimator X:**
- features: canon_wp1 RTRBM hidden state on the 14 joint angles
- plane: jPCA rotational plane (6 PCs)
- tracker: second-order PLL, ω_n = 2 rad/s
- calibration: sign and offset, on training subjects only

**Comparators:**
- **AO:** batch 21's frozen adaptive oscillator on the hip angle
- **LIN:** the same plane-plus-PLL pipeline on the raw frame plus first difference

## Confirmatory contrasts (AB15–AB30, 13 subjects; Holm over 5)
| | difference [95 % CI] | Holm p | subjects | verdict |
|---|---|---|---|---|
| C1 X beats AO at stair descent | −11.0 points [−12.3, −9.7] (AO 21.3 → X 10.3) | .0015 | 13/13 | **supported** |
| C2 X beats AO at transitions | −2.5 [−3.0, −2.0] (8.6 → 6.1) | .0015 | 13/13 | **supported** |
| C3 X not worse than AO on level ground by 1 point | X − AO = −1.15, upper bound −0.33 < +1.0 (4.00 → 2.85) | .0015 | 13/13 | **supported** |
| C4 X beats AO overall | −2.3 [−3.0, −1.6] (6.16 → 3.90) | .0015 | 12/13 | **supported** |
| C5 X beats the matched linear pipeline | −3.4 [−4.0, −2.9] (7.35 → 3.90) | .0015 | 13/13 | **supported** |

The p values were also computed exactly over all 2^13 sign patterns. The raw p is 2.4e-4 for C1, C2, C3 and C5 and 4.9e-4 for C4, so every Holm p is below .0025.

## Mean error by condition (right leg, % of the gait cycle)
| | LG | RA | RD | SA | SD | TR | overall |
|---|---|---|---|---|---|---|---|
| AO (hip, label-free) | 4.00 | **2.60** | 12.42 | 5.07 | 21.33 | 8.62 | 6.16 |
| **X (RTRBM + jPCA + PLL, label-free)** | **2.85** | 2.89 | **4.18** | **4.62** | **10.33** | **6.08** | **3.90** |
| X with W′ = 0 (reported) | 3.49 | 3.54 | 5.32 | 6.11 | 11.80 | 7.02 | 4.71 |
| LIN (raw angles + jPCA + PLL) | 6.51 | 4.69 | 8.94 | 8.99 | 10.38 | 9.42 | 7.35 |
| batch 21 supervised ridge, P frame + difference (reference) | 2.47 | 2.22 | 3.02 | 3.90 | 8.53 | 4.85 | 3.20 |

Medians follow the same order: X has an overall median of 2.61 against 2.77 for the AO. Left-leg values match the right leg (overall: X 3.91, AO 6.19). With per-subject offset calibration on the first 10 strides, X scores 3.96 and the AO 8.72; the AO is still warming up during those strides.

**Streaming:**
- The frame-by-frame path (`StreamingEncoder.step` + `UnsupervisedPhaseEstimator.step`) equals the batch path to 2.7e-15 rad.
- It costs 0.089 ms per frame (p99 0.23 ms) on one CPU thread, well inside the 16.7 ms frame budget at 60 Hz.
- The library code reproduced the development code exactly (difference 0.0) on all 10 splits before confirmation.

## What this shows
1. **A label-free estimator now beats the standard label-free method in every decision group except ramp ascent.** The reported-only start/stop group is also slightly worse (10.66 vs 10.37). It uses only a sign and an offset fit on other people. It:
   - halves the error at stair descent
   - cuts it by about 30 % at transitions
   - beats the AO on level ground as well

   Overall it reaches 3.9 % of the cycle, within 0.7 points of the batch 21 supervised ridge (3.2 %).
2. **Each part of the pipeline contributes** (development table):
   - the PLL tracker: 5.00 → 3.58 on development data
   - the jPCA plane: better than PCA2 for every feature type
   - the trainable recurrence: X beats its W′ = 0 version by 0.8 points in all 13 subjects (reported, not decision-bearing)
3. **What C5 really shows** (descriptive, not registered): the RTRBM makes the pipeline **reliable**.
   - LIN has a training-set problem. In 5 of the 10 splits its jPCA plane is good and it is close to X (3.98 vs 3.88 overall). It is even better at stair descent (6.9 vs 10.1).
   - In the other 5 splits LIN breaks down (overall 6.7–22.8), on development and confirmation data alike.
   - X stays between 3.5 and 4.3 in every split.
   - So the claim is "the learned encoder gives a stable rotational plane". The claim "the encoder adds accuracy whenever the linear method works" is **not** supported.

## Caveats (stated plainly)
- **Inspired on the same subjects.** The hypotheses grew out of batch 21 descriptives on these same confirmation subjects, as disclosed in the pre-registration. Development replicated the pattern on AB06–AB14 first (40/40 cells beat the AO), but an external stair/ramp dataset is still the clean test.
- **Unequal inputs.** X sees 14 joint angles from both legs; the AO sees one hip angle. LIN controls for channels, but a multi-channel AO was not tested.
- **Right leg alone fails.** The 3-channel version (R3) failed the development filter: worse than the AO at transitions and overall. The method needs whole-body or bilateral input, so wearable claims need a sensor ladder.
- **Joint angles, not wearables.** These are motion-capture joint angles, not IMU signals.
- **Grid edge.** ω_n = 2 rad/s was the slowest setting in the grid, so a slower loop is untested.
- **Ramp ascent.** X is slightly worse than the AO there (2.89 vs 2.60).

## Update from batch 23 (added 2026-11-28; the conclusions above are qualified, not withdrawn)
- **Most of the stair-descent advantage comes from channel count, not the RTRBM.** Given all 14 channels, a fused oscillator ensemble reaches 8.8 % at stair descent against X's 10.3 %. X still wins overall: 3.9 vs 5.3, 12 of 13 subjects, Holm p = .002. See RESULTS_23, Part A.
- **ω_n = 2 is not a grid-edge artefact.** Slower loops (0.5 and 1 rad/s) are worse overall. See RESULTS_23, Part C.
- **The pipeline fails on raw IMU input** (17 % overall). See RESULTS_23, Part B.

## What it adds to SIT-FUSE
`UnsupervisedPhaseEstimator` turns any SIT-FUSE temporal encoder into a real-time, label-free phase output. It needs unlabelled training streams to fit the plane, and optionally a sign and offset per deployment. It runs frame by frame next to the existing `StreamingEncoder` and novelty monitor.
