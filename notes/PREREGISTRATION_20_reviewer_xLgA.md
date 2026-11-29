# Pre-registration 20: learned variance versus recurrence (Reviewer xLgA, point 6)

Written 2026-11-15, before any run below exists. Paper: TMLR Paper13442, version 11. Nothing in the paper changes until this is finished, verified and discussed with Wafi.

## Question
Reviewer xLgA: "The authors have not demonstrated whether the performance improvement stems from variance parameterization or from recurrent temporal modeling." We separate the two factors with a 2x2 design on the same code, data, splits, seeds and learning rates.

| | learned variance | fixed variance (sigma = 1) |
|---|---|---|
| recurrent (W' multiplier 0.01) | `canon` (stored) | `fv` (new) |
| no recurrence (W' = 0) | `w0` (stored) | `fv_w0` (new) |

`fv` / `fv_w0` are the canonical / W'=0 configurations with sigma kept frozen at 1 for all 30 epochs (WARM = 30) and nothing else changed: same class (RTVarianceGaussianRBM), same initialisation seed, same base learning rate (reach 1.0, cohort 1 0.1, cohort 2 0.3), same W' multiplier, same 64 hidden units, schedule, batch size, gradient clipping, sampled negative particle. The stored models freeze sigma for epochs 1-15, so a new run must equal its stored counterpart exactly for epochs 1-15 and differ only from epoch 16 on.

Datasets and splits: reach seeds 1-10; gait cohort 1 splits 11-20; gait cohort 2 splits 1-10. 60 new runs (2 models x 30 splits).

Already seen before writing this: all `canon` and `w0` results (paper), and the reach results of the paper's separate fixed-variance class (RTGaussianRBM, lr 0.3, W' x1; median R^2 0.57). Never run: any fixed-variance RTVarianceGaussianRBM, and any fixed-variance model on gait.

## Measures
- Reach: test MSE, median per-channel held-out R^2, test silhouette (result.json, split level), ridge-probe R^2 for episode progress, joint speed and reach trend (episode-level inference via the rv_reach_cache / rv_reach_analysis machinery).
- Gait: walking-speed accuracy of the logistic-regression and random-forest probes (subject-level inference exactly as rv_r19_gait.py), plus test MSE and median R^2 (split level).

## Contrasts
For each dataset:
- V1 (variance, with recurrence): canon - fv
- V0 (variance, without recurrence): w0 - fv_w0
- R1 (recurrence, fixed variance): fv - fv_w0 (to set beside the existing canon - w0)
- Interaction (descriptive): (canon - fv) - (w0 - fv_w0)

Holm families: each contrast is its own family over the probes of that dataset (reach 3 probes, episode-level p; gait 2 probes per cohort, subject-level sign-flip p). Reconstruction (test MSE, median R^2) and silhouette: paired over splits, bootstrap CI over splits (10,000, seed 0), descriptive.

Gait, descriptive: fv and fv_w0 minus each of the four learned baselines (Holm over 4 per probe and cohort), to see whether the advantage over the baselines needs the learned variance.

Inference settings as in the paper: subject-level bootstrap (10,000, seed 0) and sign-flip permutation (100,000, seed 0); reach episode-cluster bootstrap (10,000, seed 0).

## Reading rules (fixed now)
- "Learning the variance improves X" only if V1 (or V0) is positive with Holm p < 0.05; "recurrence improves X under fixed variance" only if R1 is positive with Holm p < 0.05. For test MSE, an improvement means a lower value; the CI must exclude zero.
- Every result is reported, including negatives; a contrast with Holm p >= 0.05 is reported as "no detectable difference", with its interval.

## Gates (must pass before any analysis)
1. Epochs 1-15: validation MSE history of every new run equals the stored canon / w0 run of the same split bitwise.
2. sigma stays exactly 1.0 for all 30 epochs (h.json sig, and every element of the final m.sigma).
3. fv_w0 has W' exactly 0.
4. No run diverged (a diverged run is reported and its split dropped from paired contrasts).
5. Default behaviour of the gait trainer is unchanged by the new WARM option (code diff shows the default is 15).
6. Cache gates of rv_gait_cache.py and rv_reach_cache.py (stored probe values reproduced).

## Amendment 1 (2026-11-15, before any analysis of the fv / fv_w0 runs; no fv result has been looked at beyond gate checks)
Gate 1 as written cannot pass, for a reason unrelated to the fixed-variance change. Runs are checkpointed and resumed across tool calls, and this PyTorch build seeds every new process from OS entropy (`torch.initial_seed()` differs between processes), so after the first resume a run's random draws (minibatch order, negative-particle samples) are fresh. Two runs agree bitwise only up to the first resume of either. The stored `canon`/`w0` gait runs (imu_run.py) and the new runs resume at different epochs, so they agree at epoch 1 and differ from epoch 2. Evidence: canon s11 trained by rv_gait_train.py with WARM=15 and with WARM=30, each in one uninterrupted process, are identical for all 8 epochs run (runs/c1/canon_s11_g15, _g30); the fv run equals the uninterrupted WARM=30 run until its first resume (epoch 6) and differs afterwards; two runs resumed after every epoch (_P15, _P30) differ from epoch 2.
Replacement gate 1 (tests the claim that WARM=30 changes nothing but the sigma updates): with a new, off-by-default option EPOCH_SEED=1 in rv_gait_train.py (torch.manual_seed(SEED*1000+epoch) at the start of every epoch; used only for this gate), canon s11 with WARM=15 and WARM=30, resumed after every epoch, must be bitwise identical in train MSE, validation MSE and sigma for epochs 1-15 and differ from epoch 16. Result: PASSED (runs/c1/canon_s11_S15, _S30; epochs 1-15 identical; epoch 16 sigma 0.605 vs 1.000). Original gate 1 is kept in its attainable form: epoch 1 of every new run must equal the stored run bitwise.
The main fv / fv_w0 runs are unchanged (EPOCH_SEED off, as for every stored run). Paired contrasts therefore compare runs with the same split, initialisation and data whose random draws differ after epoch 1, exactly as all other paired contrasts in the paper.
Gate folders left behind (the mount does not allow deletion): runs/c1/canon_s11_{gatefv,G15,G30,g15,g30,U15,P15,P30,S15,S30}; none has a result.json, so no analysis or cache step reads them.
