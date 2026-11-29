# Results 23: fair oscillator baselines, IMU-only estimator, slower loops (PREREGISTRATION_23)

**Code** (`experiments/camargo/`):
- `cm_ph23_ao.py`: Part A
- `cm_ph22_train.py`: IMU24 training, with the new `:IMU24` job suffix
- `cm_ph23_bc.py`: Parts B and C, plus `aogyro`
- `cm_ph23_report.py`

Outputs are in `ph23/`.

**Built-in checks:**
- The hip-angle oscillator rebuilt in Part A equals batch 21's AO exactly (difference 0.0) on all 13 subjects.
- X at ω_n = 2 rebuilt in Part C equals batch 22's X exactly (0.0) in all 10 splits.
- Every p value was also computed by exact enumeration over all 2^13 sign patterns, and agrees.
- None of the 20 IMU24 RTRBMs diverged.

**Reminder:** AB15–AB30 have been used before (batches 13, 21 and 22), so these tests are secondary. The external Gregg dataset is the clean test.

## Part A: give the oscillator all 14 channels (fairness)
**AO-best** is the best single channel on the development subjects: `hip_flexion_l` (development error 5.62; right hip 5.64). **AO-fused** is the circular mean of the 14 calibrated channel oscillators.

| | difference [95 % CI] | Holm p | subjects | verdict |
|---|---|---|---|---|
| A1 X beats AO-best overall | +2.50 [+1.44, +3.94] | .0017 | 12/13 | **supported** |
| A2 X beats AO-fused overall | +1.41 [+0.89, +1.91] | .0021 | 12/13 | **supported** |
| A3 X beats AO-best at stair descent | +10.7 [+9.0, +12.3] | .0012 | 13/13 | **supported** |
| A4 X beats AO-fused at stair descent | **−1.55** [−2.83, +0.02] | .070 | 1/13 | **not supported** (AO-fused is better) |

| (%, right leg, AB15–AB30) | LG | RA | RD | SA | SD | TR | overall |
|---|---|---|---|---|---|---|---|
| X (batch 22) | **2.85** | **2.89** | **4.18** | **4.62** | 10.33 | **6.08** | **3.90** |
| AO-fused (14 channels) | 4.38 | 3.34 | 7.65 | 8.58 | **8.78** | 6.53 | 5.31 |
| AO-best (left hip) | 4.89 | 2.74 | 9.86 | 4.84 | 21.01 | 8.62 | 6.40 |
| AO-hip right (batch 21) | 4.00 | 2.60 | 12.42 | 5.07 | 21.33 | 8.62 | 6.16 |

**What this changes in RESULTS_22.** Most of X's advantage at stair descent comes from **seeing many channels**. RTRBM-specific processing contributes little of it. Given all 14 channels, a plain oscillator ensemble does as well as X at stair descent, or better (8.8 vs 10.3, 12 of 13 subjects, not significant).

X still wins **overall** (3.9 vs 5.3, 12/13 subjects), on level ground and descents, at transitions and on stair ascent. The defensible claim is now: "best overall label-free estimator, and the only single estimator that stays good across all conditions". "Uniquely good at stair descent" is no longer supported.

## Part B: IMU-only input (wearables)
| | difference [95 % CI] | Holm p | subjects | verdict |
|---|---|---|---|---|
| B1 X-IMU beats AO-hip overall | **−11.3** [−12.5, −10.0] | <.001 | 0/13 | **not supported** (much worse) |
| B2 X-IMU beats AO-hip at stair descent | +3.2 [+1.8, +4.8] | .0035 | 11/13 | supported, but see below |
| B3 X-IMU beats LIN-IMU overall | **−1.6** [−2.7, −0.6] | .0099 | 2/13 | **not supported** (worse) |

**Overall errors:**
- X-IMU: 17.4 % on confirmation, 18.1 % on development
- LIN-IMU: 15.9 %
- AO on the thigh gyroscope: 10.4 %
- AO on the motion-capture hip angle: 6.2 %

**The pipeline fails on raw IMU input.** B2 passes only because every IMU method is poor at stair descent. Errors near 18 % everywhere mean the estimator isn't tracking the gait cycle in any condition, so B2 is not evidence of usefulness.

**Data-quality finding (not registered).** On level ground, the correlation between `thigh_Gyro_Z` and right hip angular velocity is:
- 0.58–0.94 for most subjects
- 0.34 for AB21, and 0.15–0.20 for AB27, AB28 and AB30

So the IMU axes are inconsistent across Camargo subjects. Those four subjects have the worst thigh-gyro AO errors (15–31 %). This explains part of the drop from development to confirmation for the gyro AO.

It does **not** explain X-IMU's failure, which is just as bad on development subjects (18 %). Raw multi-axis IMU signals, including gravity-dominated accelerometers, don't give the RTRBM a rotational plane the way joint angles do.

**Next step for wearables:** derive segment angles from the IMUs (orientation estimation), or align the sensor axes per subject, before trying this again.

## Part C: slower loops (reported only)
| ω_n (rad/s) | LG | SD | TR | overall (confirmation) | overall (development) |
|---|---|---|---|---|---|
| 0.5 | 4.71 | 8.06 | 9.25 | 6.65 | 6.42 |
| 1 | 3.47 | 7.98 | 6.90 | 4.70 | 4.51 |
| **2 (frozen)** | **2.85** | 10.33 | **6.08** | **3.90** | **3.58** |

**Slower loops are worse overall.** Combined with batch 22's development grid (4, 8 and 16 were also worse), ω_n = 2 is an interior optimum, so the grid-edge worry from RESULTS_22 is resolved.

Slower loops help at stair descent (8.0 at ω_n = 1). That fits the Part A picture: smoothing more helps where the signal is short and irregular, and hurts elsewhere. A condition-adaptive bandwidth is a possible future extension. It is untested.

## Bottom line after batches 21–23
- **Joint-angle input:** the RTRBM + jPCA + PLL estimator is the most accurate label-free phase estimator tested, overall and on level ground, descents, transitions and stair ascent. On stair descent, a 14-channel oscillator ensemble matches or beats it.
- **IMU input:** the method doesn't work as is.
- **Next test:** the external Gregg dataset (pre-registration 24), with motion-capture joint angles, stairs, inclines and transitions.
