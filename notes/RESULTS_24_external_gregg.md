# Results 24: external validation on the Gregg-lab dataset (PREREGISTRATION_24 + Amendments 1–2)

**Data:** Reznick et al. 2021, `Streaming.mat` (MD5 checked against figshare).
- 10 able-bodied participants, recorded in another lab with another joint-angle model (Vicon Plug-in Gait).
- Treadmill walking at 0, ±5 and ±10° with speed changes and accelerations from rest; stairs at four inclines with walk–stair transitions.
- Nothing from these participants was used before this test.

**Protocol:**
- 5 folds, each training on 8 participants and testing on 2.
- Per fold: a canon_wp1 and a w0 RTRBM, trained with the frozen recipe. None of the 10 models diverged. Final training MSE: canon_wp1 47.6–52.2, w0 69.1–79.1.
- The estimator pipeline is frozen from Camargo batch 22: jPCA plane, PLL with ω_n = 2, sign-and-offset calibration on the training participants.

**Code** (`experiments/gregg/`): `gg_data.py`, `gg_run.py`, `gg_report.py`, `gg_diag.py`, `gg_verify.py` (13 independent checks, all passing). Outputs are in `gg/`.

## Confirmatory tests (10 participants; exact sign-flip over 2^10; Holm over 6)
| | difference [95 % CI] | Holm p | participants | verdict |
|---|---|---|---|---|
| G1 X beats AO-hip overall | 9.6 points [7.9, 11.4] (13.66 → 4.05) | .012 | 10/10 | **supported** |
| G2 X beats AO-hip at stair descent | 6.7 [3.4, 10.0] (14.00 → 7.26) | .012 | 9/10 | **supported** |
| G3 X beats AO-hip at transitions | 1.5 [0.6, 2.7] (7.72 → 6.18) | .012 | 9/10 | **supported** |
| G4 X beats AO-fused (12 channels) overall | 6.3 [5.2, 7.5] (10.37 → 4.05) | .012 | 10/10 | **supported** |
| G5 X beats LIN (same pipeline on raw angles) overall | 5.1 [3.2, 7.0] (9.20 → 4.05) | .012 | 10/10 | **supported** |
| G6 X beats X with W′ = 0 overall | 0.8 [0.4, 1.2] (4.88 → 4.05) | .012 | 9/10 | **supported** |

With 10 participants, the smallest possible two-sided p is 2/1024 = .002, so a Holm p of .012 is the best attainable for six tests. Every test reached it.

## Mean error by condition (right leg, % of the gait cycle)
| | treadmill level | incline | decline | stair ascent | stair descent | walk–stair transitions | overall |
|---|---|---|---|---|---|---|---|
| **X** | **3.29** | **4.06** | **3.65** | **4.39** | **7.26** | **6.18** | **4.05** |
| X with W′ = 0 | 3.89 | 4.15 | 4.72 | 4.72 | 12.91 | 8.10 | 4.88 |
| LIN | 5.68 | 4.73 | 14.05 | 6.31 | 21.99 | 11.80 | 9.20 |
| AO-hip | 10.89 | 11.34 | 19.36 | 6.82 | 14.00 | 7.72 | 13.66 |
| AO-fused | 8.95 | 8.20 | 14.31 | 5.72 | 12.40 | 7.15 | 10.37 |

- **Medians:** X 2.48 overall against AO-hip 7.55.
- **Stairs scored from t = 0** instead of t ≥ 2 s (secondary): unchanged. X scores 7.24 at stair descent and 4.09 overall.
- **Accuracy holds across datasets:** X's overall error on this external dataset (4.05 %) is close to its Camargo confirmation error (3.90 %).

## Why the oscillator does so much worse here (descriptive, not registered; `gg_diag.py`)
Treadmill error split by the task segments in `events.cutPoints`:

| treadmill segment | X | AO-hip | X better |
|---|---|---|---|
| steady speed | 2.55 | 11.80 | 10/10 |
| acceleration or deceleration (from or to rest) | 7.59 | 23.39 | 10/10 |
| between tasks (speed changes) | 5.42 | 17.81 | 10/10 |

- **The AO is good on some steady trials** (about 1.5–3.5 % for AB01), on par with its Camargo level-ground error.
- **It is near chance during accelerations from rest** (about 22 %).
- **In several trials it loses lock entirely.** For example, AB02's decline trials sit at about 25 %, which is chance level. This is the AO's known weakness with speed changes, and the Gregg protocol is full of them.
- **These AO gains were tuned on Camargo** (τ_ω = 4 s). That was pre-registered, but it means the AO comparison partly measures how badly a fixed-gain oscillator copes with this protocol.
- **The comparisons that don't depend on the AO tell the same story:** X beats LIN by 5.1 points and its own W′ = 0 version by 0.8.

## What this establishes
1. **The estimator transfers.** It was trained per fold on unseen people from another lab and joint-angle model, with no re-tuning. It keeps its accuracy (4 % of the cycle) and beats every label-free comparator in all six pre-registered tests.
2. **The learned encoder matters on this dataset.** On Camargo, the raw-angle version (LIN) was close to X whenever its plane fit worked. Here LIN is worse in all 10 participants, by 5.1 points on average, and fails badly at decline (14 %) and stair descent (22 %).
3. **Recurrence matters.** X beats its W′ = 0 version in 9 of 10 participants, with the biggest gap at stair descent (7.3 vs 12.9).
4. **The batch 23 caveat about stair descent does not recur here.** On Camargo, a 14-channel oscillator matched X at stair descent. Here X beats AO-fused there too (7.3 vs 12.4). This comparison is reported, not tested.

## Caveats
- **Small sample.** There are 10 participants, so the p values are floored at .002 per test.
- **Still not wearables.** These are motion-capture joint angles; batch 23 showed raw IMU input fails.
- **Camargo-tuned AO.** The AO is the standard method with Camargo-tuned gains. A per-dataset-tuned AO, or a hybrid AO, could do better on this protocol's speed changes.
- **Stairs are short.** The stair trials are 4-step stairs, and stair results rest on 3 strides per trial.
- **Right leg only.** Left-leg numbers were computed during evaluation but not summarised here.
