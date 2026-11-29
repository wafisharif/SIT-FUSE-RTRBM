# Results 21: label-free gait phase pilot (PREREGISTRATION_21 + Amendments 1–2, Addendum S)

**Code** (`experiments/camargo/`):
- `cm_lf_prep.py`: right-leg phase tables
- `cm_lf_data.py`: streams, groups and scoring masks
- `cm_lf_est.py`: estimators and calibration, with 7 unit tests in `test_cm_lf_est.py`
- `cm_lf_run.py`: stages psi, dev, base and rbm
- `cm_lf_report.py`
- `cm_lf_verify.py`: 48 independent checks, all passing

**Raw outputs** (`experiments/camargo/lf/`): `frozen.json` (development choices, written before any confirmation number), `base.json`, `rbm_s1..10.json`, `report.txt`, `verdicts.json`.

**Setup:**
- **Confirmation subjects:** AB15–AB30 (13).
- **Development choices** (AB06–AB14 only):
  - AO grid point τ_ω = 4 s, τ_α = 2 s
  - BL\* = that AO
  - development overall errors: PP-vel 8.43 %, PP-int 7.30 %, AO 5.64 %
- **Metric:** right-leg mean circular error, % of the gait cycle.

## Verdicts
| hypothesis | difference [95 % CI] | p (Holm) | subjects | verdict |
|---|---|---|---|---|
| L1a BL\* worse at stair descent than level | +17.3 [+15.5, +19.4] | 5.8e-4 | 13/13 | supported |
| L1b BL\* worse at transitions than level | +4.6 [+3.6, +5.4] | 5.8e-4 | 12/13 | supported |
| **L1** | | | | **supported** |
| **L2** RT-wp1 label-free beats W′=0 | +3.0 [+2.9, +3.2] | 2.9e-4 | 13/13 | **supported** |
| **L3** RT-wp1 label-free beats BL\* | +0.2 [−0.5, +1.0] | .61 | 6/13 | **not supported** |

The exact sign-flip p from all 2^13 sign patterns agrees with the stored p in every row: 2.4e-4, 4.9e-4, 2.4e-4 and .61.

## Mean error by condition (right leg, %)
| estimator | labels used | LG | RA | RD | SA | SD | TR | overall |
|---|---|---|---|---|---|---|---|---|
| PP-vel (hip angle) | sign + offset | 7.14 | 5.04 | 10.07 | 6.75 | 28.87 | 12.39 | 8.93 |
| PP-int (hip angle) | sign + offset | 4.79 | 4.62 | 10.35 | 6.75 | 28.88 | 12.44 | 7.63 |
| AO (hip angle) = BL\* | sign + offset | **4.00** | **2.60** | 12.42 | **5.07** | 21.33 | 8.62 | 6.16 |
| RT-wp1, top-2 PC angle | sign + offset | 4.93 | 5.66 | **5.65** | 8.49 | **12.86** | **7.55** | **5.95** |
| RT-w0 (W′=0), top-2 PC angle | sign + offset | 8.05 | 7.60 | 9.59 | 11.13 | 14.88 | 10.55 | 8.96 |
| RT-canon (W′ lr ×0.01) | sign + offset | 7.52 | 7.45 | 8.82 | 11.05 | 13.89 | 10.04 | 8.45 |
| PCA on P frames | sign + offset | 12.76 | 12.94 | 12.53 | 17.58 | 15.47 | 14.56 | 13.35 |
| PCA on P frame + difference | sign + offset | 10.08 | 9.93 | 10.28 | 13.52 | 13.60 | 12.11 | 10.71 |
| supervised ridge, hip (θ, θ̇) | full | 7.01 | 5.24 | 11.69 | 7.04 | 27.03 | 12.28 | 8.97 |
| supervised ridge, P frame + difference | full | 2.47 | 2.22 | 3.02 | 3.90 | 8.53 | 4.85 | 3.20 |
| supervised ridge, RT-wp1 hidden | full | 3.55 | 3.76 | 4.37 | 5.57 | 9.32 | 6.12 | 4.40 |

Medians show the same ordering. The medians for AO / RT-wp1 are LG 2.0 / 4.0, SD 20.8 / 12.1, overall 2.8 / 4.5. Left-leg numbers match the right leg to within 0.8 points in every cell except SS, and to within 0.3 points for every overall value.

## What this means
1. **The literature's weak spot is real on this data (L1).** The best label-free method, an adaptive oscillator, is accurate on level ground (4.0 %) and ramps. Its error is five times larger at stair descent (21 %) and twice as large at transitions. Both phase portraits fail even more at stair descent (29 %). These are the target regimes for the PLOS model, as the pre-registration said they would be.
2. **Recurrence already produces a usable label-free phase code (L2), against my pre-registered expectation.** I expected L2 to fail.
   - The top two principal components of the canon_wp1 hidden state rotate with the gait cycle. Read with just one sign and one offset, they give 5.95 % error against 8.96 % for the W′=0 model, better in all 13 subjects and all 10 splits.
   - The canonical model (W′ lr ×0.01) gets 8.45 %, close to W′=0. So this follows batches 7, 8 and 13: the benefit needs a freely trainable W′.
   - It is not a linear-projection artefact. PCA on the same 14 joint angles gives 13.4 %, and on angles plus differences 10.7 %.
   - The oracle search picked PCs 1–2 in all 10 splits, so the phase sits on the top two axes.
3. **Overall, the RTRBM ties the adaptive oscillator (L3 not supported).** The tie hides opposite profiles. The following is descriptive and was not registered as a test:
   - RT-wp1 roughly halves the AO's error at ramp descent (5.7 vs 12.4) and stair descent (12.9 vs 21.3), and is better at transitions (7.6 vs 8.6).
   - It is worse on level ground (4.9 vs 4.0), ramp ascent and stair ascent.
   - This needs a pre-registered test before anyone claims it.

## Caveats
- **Unequal inputs.** RT-wp1 sees 14 joint angles from both legs; the label-free baselines see one hip angle. The PCA references show that more channels alone don't produce the effect, but phase portraits built on other joints were not tested. A fair comparison needs matched inputs, which is the job of the input ladder.
- **Grid boundary.** The AO grid point was chosen at the edge of the registered grid (τ_ω = 4 s, the slowest value), so a slower AO might do better. AO also needs time to converge:
  - With per-subject offset calibration on the first 10 strides, its error rises to 8.7 %, because those strides fall in its warm-up.
  - Excluding the first 5 s of each trial gives 6.6 %.
- **Reused subjects.** AB15–AB30 were used in earlier batches with left-leg labels.
- **Label-free is not supervised-good.** Supervised frame-plus-difference reaches 3.2 % overall and 8.5 % at stair descent. Label-free methods are still about twice as bad.

## Consequence for pre-registration 22
- The rotation-structured model should be judged where label-free methods fail: stair descent, ramp descent and transitions.
- It should start from the finding that a trainable W′ already makes a rotating code.
- It needs matched inputs (the hip angle alone, then more sensors) so it can be compared fairly with the AO.
- **Suggested hypotheses** (to agree with Nick first):
  - (i) the new model beats AO at stair descent and transitions on matched inputs
  - (ii) it does not lose to AO on level ground by more than a pre-set margin
