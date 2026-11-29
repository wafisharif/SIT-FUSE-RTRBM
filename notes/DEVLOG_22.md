# Development log, batch 22 (PREREGISTRATION_22). AB06–AB14 only.

Every development run is listed here. No AB15–AB30 quantity of the new pipeline was computed before `ph22/frozen.json` was written (2026-11-28).

## Runs
1. **R3 RTRBMs trained** (`cm_ph22_train.py`; canon_wp1 and w0 × 10 splits): 20 models, none diverged.
   - Final training reconstruction MSE: canon_wp1 17.2–18.2; w0 31.9–36.6.
   - W′ max |w|: 2.9–6.7 for canon_wp1, 0 for w0.
   - The per-epoch torch reseed (seed·1000 + epoch) is the one deliberate difference from `cm_run.run_job`. It makes resumed runs reproducible.
2. **Development evaluation** (`cm_ph22_dev.py`; P14 and R3 × 10 splits; 54 candidates plus the AO).
   - The first P14 runs for seeds 1 and 2 used per-trial `model.forward`.
   - The code was then switched to zero-padded batches of trials, for speed. Seed 2 rerun with the batched code matched the original to 1.3e-7 in every cell.
   - All 20 files were then produced with the batched code. The originals are kept in `ph22/old/`.
3. **Selection** (`cm_ph22_select.py --freeze`): full table in `experiments/camargo/ph22/dev_table.md`.

## Development results (mean of 40 split × held-out-subject cells; right leg, % of cycle)
| | LG | RA | RD | SA | SD | TR | overall |
|---|---|---|---|---|---|---|---|
| AO (hip; frozen gains, recalibrated per split) | 3.13 | 3.13 | 13.41 | 4.74 | 21.66 | 8.88 | 5.86 |
| **X = RT\|jpca\|pll2, P14 (selected)** | 2.34 | 2.89 | 3.55 | 4.66 | 10.41 | 6.17 | **3.58** |
| RT\|jpca\|pll2w, P14 (best, 0.026 lower; lost the tie to the unweighted version) | 2.33 | 2.97 | 3.58 | 4.49 | 9.73 | 6.21 | 3.56 |
| RT\|jpca\|none, P14 (no tracker) | 3.87 | 4.43 | 4.96 | 6.61 | 12.57 | 6.93 | 5.00 |
| RT0\|jpca\|pll2, P14 (W′ = 0) | 2.90 | 3.67 | 4.39 | 6.06 | 10.94 | 6.87 | 4.23 |
| LIN\|jpca\|pll2, P14 (matched linear control) | 5.98 | 4.40 | 7.78 | 8.17 | 9.00 | 8.69 | 6.69 |
| best R3 RT candidate (RT\|jpca\|pll2w) | 4.66 | 6.41 | 13.63 | 9.24 | 19.51 | 12.80 | 7.86 |
| best R3 candidate of any kind (LIN\|pca2\|pll2w) | 4.77 | 4.67 | 10.15 | 5.03 | 9.28 | 9.72 | 6.35 |

**X beat the AO overall in 40 of 40 cells, and LIN in 32 of 40** (mean difference −3.1 points).

## Observations
- **The tracker matters most.** With jPCA, adding the PLL lowers the RT error from 5.00 to 3.58 overall and from 3.87 to 2.34 on level ground.
- **jPCA beats PCA2** for every feature type.
- **R3 fails.** No R3 RT candidate passed the SD/TR filter. The best R3 RT candidate is slightly better than the AO at stair descent (19.5 vs 21.7) but much worse at transitions (12.8 vs 8.9) and overall (7.86 vs 5.86). The 14-channel input carries information the 3-channel input lacks, probably the contralateral leg and pelvis. This negative stands.
- **At stair descent, the matched linear control (9.00) is better than X (10.41).** X wins overall because of level ground, ramps and transitions. C1 and C5 could go either way on confirmation.
- **The best ω_n sits at the edge of the registered grid** (2 rad/s, the slowest), so a slower loop might be better. The grid was not extended, because the candidate set was fixed in the pre-registration. Lower ω_n can be explored in a later batch.

## Frozen (`ph22/frozen.json`)
- Input P14
- **X** = canon_wp1 hidden state → jPCA plane (6 PCs) → PLL with ω_n = 2 rad/s, ζ = 0.707, unweighted
- **LIN** = the same pipeline on standardised frame plus first difference
- **Reported only:** the W′ = 0 version (RT0\|jpca\|pll2)
- **AO** = batch 21's frozen BL\*, with batch 21's frozen calibration
