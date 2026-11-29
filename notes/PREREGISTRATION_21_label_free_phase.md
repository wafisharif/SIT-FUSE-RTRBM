# Pre-registration 21: label-free gait phase, pilot for the PLOS study (family of three)

Written 2026-11-27, before any quantity in this document was computed. Only the data checks listed under "Facts verified before writing" were run. This is the first batch of the PLOS direction (Option A: label-free gait-phase estimation with an oscillatory recurrent energy model). It builds nothing new. It measures (a) how well existing label-free methods do across terrains and transitions, and (b) whether the existing RTRBM state already contains a label-free phase variable. The rotation-structured model gets its own pre-registration (22) after this pilot.

## Why this question
Supervised phase estimators work well (Kang et al. 2021: about 5 % RMSE across modes; our batch 13 frame-plus-difference ridge: 1.95 % median error). They need labelled gait events for every new user and setting. Label-free methods (phase portraits of the thigh or hip angle, adaptive oscillators) need no labels, but the literature reports they struggle at stair descent (small hip range, so small angle changes map to large phase changes), during speed changes, and at transitions. Closest existing label-free learned work:
- an unsupervised network on mocap ankle positions, tested on level walking only (PLOS ONE 2024, PMC11530039)
- the phase autoencoder for limit-cycle oscillators (Yawata et al., Chaos 2024), tested on simulated oscillators

Neither has been tested on stairs, ramps or transitions. Before building a model for those regimes, we need the bar it has to beat, and where that bar is weakest.

## Facts verified before writing (data only, no phase errors computed)
- `gcRight` and `gcLeft` raw tables exist for all 22 subjects (AB06–AB30, no AB22/26/29). Each subject has 133–153 files, the same count per side.
- The Camargo IMUs sit on the right side. Right `hip_flexion_r` velocity correlates with `thigh_Gyro_Z` at r = 0.86–0.93 on AB06 level-ground trials (left: −0.57 to −0.65).
- So this batch uses the **right-leg** phase (`gcRight`, `HeelStrike` column, 0–100 %), which deviates from batches 7, 8 and 13 (left leg). The reason is that every sensor rung of the later ladder is right-sided.

## Data and splits
- **Development subjects:** AB06–AB14. All choices are made here (best baseline, adaptive-oscillator grid).
- **Confirmation subjects:** AB15–AB30 (13 subjects). Every decision-bearing number comes from these.
- **Honest caveat:** the confirmation subjects were already used in batch 13 and the replication batch (left-leg phase). The right-leg label is new on them, but they are not untouched.
- **Streams:** whole trials at 60 Hz (the resampling of `camargo_data.load_trial`).
- **Scorable frames:** every 5th frame (t % 5 == 0) with:
  - valid right-leg segmentation (not inside a run of more than 3 consecutive zero source samples)
  - finite phase
  - frame label in one of the groups below
  - at least 120 frames (2 s) after trial start, so every causal method has a full trailing window
- **Condition groups, from the per-frame `label`.** The label vocabulary was checked on all 22 subjects and is identical across them (treadmill trials are all `walk`): `idle, stand, turn1, turn2, walk, rampascent, rampdescent, stairascent, stairdescent`, plus transitions joined by `-`.
  - LG: `walk` (treadmill and level ground)
  - RA / RD: `rampascent` / `rampdescent`
  - SA / SD: `stairascent` / `stairdescent`
  - TR (terrain transitions): `walk-rampascent`, `rampascent-walk`, `walk-rampdescent`, `rampdescent-walk`, `walk-stairascent`, `stairascent-walk`, `walk-stairdescent`, `stairdescent-walk`
  - **Not scored for decisions:**
    - `idle` and `stand`
    - `turn1` and `turn2`
    - start/stop transitions (`stand-walk`, `walk-stand`). Turns and start/stop are reported separately as TU and SS.

## Estimators

### Label-free baselines (input: right hip flexion angle θ at 60 Hz; all causal)
All three normalise causally over a trailing 2 s window (120 frames, fixed now): centre c = (max + min)/2, half-range r = (max − min)/2, computed separately for each signal.
- **PP-vel:** phase portrait from angle and velocity. ψ = atan2(−θ̇_n, θ_n), where θ_n = (θ − c_θ)/r_θ, θ̇ is the backward difference, and θ̇_n is θ̇ normalised the same way.
- **PP-int:** phase portrait from angle and integral, following Quintero et al. 2018. ψ = atan2(I_n, θ_n). I is a leaky integral of (θ − c_θ) with a 1 s time constant (removes drift), normalised the same way.
- **AO:** adaptive frequency oscillator in the Ronsse et al. style, 3 harmonics, input θ standardised with training statistics. Output ψ is the oscillator phase.
  - Gains (ν_φ, ν_ω) come from the grid {2, 5, 10, 20} × {0.5, 1, 2, 5}.
  - The grid point is chosen on AB06–AB14 only, by mean circular error after calibration, then frozen.

**Best label-free baseline (BL\*):** the one of the three with the lowest overall mean error on AB06–AB14, frozen before AB15–AB30 is scored.

### Label-free readout of existing frozen RTRBMs
- **Models:** `runs/P_all/{canon_wp1, w0, canon}_s{1..10}`, input P (14 joint angles, both legs). No retraining.
- **Hidden states:** streamed over whole trials with `model.forward`, which is exactly equal to the streaming path (batch 13, S1).
- **Readout:** PCA with 2 components, fit on the hidden states of that split's training subjects (scorable frames). ψ = atan2(PC2, PC1).
- **Label-free references, read out the same way:**
  - **PCA-frame:** PCA on the 14 standardised P channels
  - **PCA-framediff:** PCA on 28 channels (frame plus first difference)

### Calibration (the only use of labels by label-free methods)
- Predicted phase p̂ = (s·ψ + δ) mod 2π, with sign s ∈ {+1, −1} and offset δ.
- (s, δ) are fit by minimising mean circular error on training subjects:
  - for baselines: all development subjects
  - for RTRBM and PCA readouts: that split's training subjects
- **Secondary, reported only:** a per-subject offset fit on that subject's first 10 right-leg strides.

### Supervised references (reported, not label-free)
Ridge (α = 1) to (sin, cos) of phase, trained on development subjects:
- on (θ, θ̇) of the right hip
- on P frame plus difference (the batch 13 ceiling)
- on canon_wp1 hidden states

## Metric
Circular absolute error in % of the gait cycle, per scorable frame. It is averaged within subject and condition group, then over groups weighted by frame count for "overall". For RTRBM and PCA readouts, the error is averaged over the 10 splits within each subject before any test.

**Statistics:**
- paired over the 13 confirmation subjects
- subject-level bootstrap 95 % CI (10,000 resamples)
- sign-flip permutation p (100,000)
- Holm within each hypothesis; family α = .05/3 = .0167 per hypothesis

## Hypotheses
- **L1 (where label-free methods fail).** BL\* error is higher at SD than at LG, and higher at TR than at LG. Two contrasts, Holm within.
- **L2 (does recurrence already make a rotating code?).** canon_wp1 label-free PCA-angle error < w0 label-free PCA-angle error, overall. One contrast.
- **L3 (does the existing RTRBM already beat portraits?).** canon_wp1 label-free PCA-angle error < BL\* error, overall. One contrast.

## Reported, not decision-bearing
- every estimator's error per condition group
- median errors
- the per-subject-offset calibration
- the supervised references and the gap between label-free and supervised methods
- the AO grid on development subjects
- left-leg (`gcLeft`) versions of all numbers
- canon (lr ×0.01) readouts
- an **oracle 2-D pair:** the pair of PCs among the top 10 chosen with labels. It is labelled as not label-free and shows whether phase sits in the hidden state but off the top-2 axes.

## Interpretation rules (fixed now)
- **L1 supported:** SD and TR are the target regimes. The PLOS model has to show its benefit there, and an overall-only improvement will not be claimed as the contribution.
- **L1 fails:** label-free portraits are already uniform across terrains. Option A then has to compete on overall accuracy or label efficiency, and I will flag this to Nick as a reason to reconsider the direction.
- **L2 fails:** recurrence under the reconstruction objective does not produce a rotating code. This is the expected outcome, and it motivates the rotation-structured W′. It is not evidence against the new model.
- **L3 supported:** an existing model already does label-free phase, which would change the plan (fewer new parts needed). I will report it and revisit the design before pre-registration 22.

## Rules
- No change to estimators, windows, grids, groups or hypotheses after any confirmation-subject number is seen.
- A code-path sanity run on AB06 only (development) is allowed, and its numbers will be listed in an addendum.
- All three hypotheses are reported whatever their outcome.

## Amendment 1 (2026-11-28, before any phase error was computed)
I read the primary source for the adaptive oscillator: Ronsse et al., "Real-time estimate of velocity and acceleration of quasi-periodic signals using adaptive oscillators", IEEE T-RO 2013, Eqs. 6 and 16–18. The registered grid "(ν_φ, ν_ω) ∈ {2, 5, 10, 20} × {0.5, 1, 2, 5}" ignores that paper's synthesis rule, which ties ν_φ to ν_ω. It also has no amplitude gain η. Before any AO output was computed, the AO is specified exactly as follows.

**Equations (Ronsse Eq. 6):**
- Error: F = θ − θ̂, where θ̂ = α_0 + Σ_{i=1..3} α_i sin φ_i
- Phases: φ̇_i = iω + ν_φ F / A · cos φ_i
- Frequency: ω̇ = ν_ω F / A · cos φ_1
- Amplitudes: α̇_i = η F sin φ_i, and α̇_0 = η F

**Choices the paper leaves open:**
- A = Σ_{i=1..3} |α_i|, floored at 0.05. This is my reading of Σα_i; the floor avoids division by zero.
- θ is the right hip flexion angle, standardised with the pooled mean and SD of AB06–AB14.
- The estimated phase is ψ = φ_1, wrapped to [0, 2π).

**Gains from Ronsse's synthesis rules (Eqs. 16–18):**
- η = 2/τ_α
- ν_ω = 20/τ_ω²
- ν_φ = √(24.2 ν_ω)

**Grid:** τ_ω ∈ {0.5, 1, 2, 4} s × τ_α ∈ {0.5, 1, 2, 4} s, 16 points. This covers roughly 0.5–4 gait periods, close to the range the paper validates (0.2T–5T). The grid point is chosen on AB06–AB14 as registered.

**Integration and state:**
- Forward Euler, 10 substeps per 60 Hz frame, input held constant within a frame.
- ω is clamped to [2π·0.3, 2π·3] rad/s; how often the clamp fires is reported.
- State is reset at every trial start: φ_i = 0, ω = 2π/1.1 rad/s, α_0 = 0, α_i = 0.1.

**Secondary analysis:** because the AO needs time to converge, AO errors that exclude the first 5 s of each trial are also reported (not decision-bearing).

Nothing else changes.

## Amendment 2 (2026-11-28, while writing the code, before any phase error was computed)
These details were left open above. Each is fixed here before any number exists.

**Testing and selection**
1. **Test direction.** Sign-flip permutation p is two-sided: (#{|mean of sign-flipped differences| ≥ |observed mean|} + 1)/(100,000 + 1). A hypothesis is supported only if:
   - the mean difference is in the predicted direction
   - the Holm-adjusted p is below .0167
   - the bootstrap 95 % CI excludes 0

   The CI rule matches batches 7–13.
2. **"Overall" error** for selection (AO grid point, BL\*): the mean over the 9 development subjects of each subject's frame-weighted error over the six decision groups. The same definition is used for decisions on the confirmation subjects.

**Calibration**

3. **How (s, δ) is fit.** For each s, δ is the minimiser of mean circular absolute error on the calibration frames, found in two passes:
   - a 720-point grid over [0, 2π) on at most 50,000 calibration frames (fixed random subsample, seed 0)
   - refinement on all calibration frames over ±1 grid step, in 200 steps

   The best (s, δ) over both signs is kept.
4. **Baseline calibration frames:** all scorable decision-group frames of AB06–AB14, pooled. **RTRBM, PCA and supervised calibration frames:** all scorable decision-group frames of that split's 5 training subjects (`cm_split.subject_split(seed)`).
5. **Per-subject offset (secondary):**
   - The subject's trials are taken in sorted file order. Calibration frames are its scorable decision-group frames up to and including the 10th right heel strike.
   - A heel strike is a drop of more than 50 phase points between consecutive scored frames of one trial.
   - s stays as fitted globally; δ is refit. Errors are computed on the remaining frames.

**Estimators**

6. **Scaling for all estimators:** each split's own training StandardScaler (`cm_split.get_split(seed, "P")["sc"]`, the scaler its models were trained with) standardises the P streams, as in batch 13.
7. **PCA-framediff:** the 14 difference channels (Z_t − Z_{t−1}, zero at t = 0) are divided by their per-channel SD on the calibration frames before PCA, so both halves have unit scale.
8. **Small-number guards:**
   - Phase-portrait half-ranges are floored at 1e-6.
   - Trailing statistics use the available frames when t < 119. This only matters for unscored frames, since scoring starts at t ≥ 120.
9. **Oracle PC pair (reported only):** PCA with 10 components. Each of the 45 pairs is calibrated on a fixed 10,000-frame subsample of the training frames (seed 0), and the pair with the lowest calibration error is evaluated on the test subjects.

**Reporting**

10. **Supervised references (reported only):** standardised features, then ridge (α = 1) to (sin, cos), trained on the scored frames of each split's training subjects and averaged over the 10 splits. The three feature sets:
    - (θ, θ̇) of the right hip
    - P frame plus difference
    - canon_wp1 hidden state
11. **Medians:** per subject and group, the frame median, averaged over splits where splits apply.

## Addendum S (code-path sanity run on AB06 only, 2026-11-28, before the development and confirmation runs)
Run with `LF_SANITY=1` into the separate folder `experiments/camargo/lf_sanity/`. Calibration and theta statistics were fit on AB06 alone, and AB06 was also the evaluation subject. These numbers check the code only and play no role in any decision.

**Baselines on AB06** (right-leg mean circular error, % of cycle, all decision groups):
- PP-vel 8.09
- PP-int 7.14
- AO (τ_ω = 4, τ_α = 2): 6.05

**Stair descent is the outlier:** 29.8 (PP-vel), 31.4 (PP-int), 21.7 (AO), against level-ground errors of 2.8–6.4.

**AO stability:** with τ_ω ≤ 2 s, ω hits the 0.3 Hz lower clamp during idle and standing stretches. The counts are substeps, ten per frame. At τ_ω = 4 s it rarely hits the clamp. This is the method's behaviour under fast gains, not a coding fault: a plain-Python reference implementation matches the numba kernel to 1e-9 rad, and the frequency step response has a 63 % time of 1.10 s for τ_ω = 1 s. The synthesis rule predicts 1 s, so the deviation is 10 %, measured on a cycle-smoothed ω.

**Split 1 readouts on AB06** (all decision groups):
- label-free PCA angle: canon_wp1 6.27, w0 8.73, canon 6.32, PCA-frame 11.94, PCA-framediff 10.94
- supervised: hip ridge 8.01, P frame-plus-difference 2.59, canon_wp1 hidden state 3.51

All stages run end to end. No code was changed after this run.

## Sources for the positioning above
- Kang et al. 2021, IEEE RA-L, real-time gait phase estimation for a hip exoskeleton across modes (CNN, 5.04 % RMSE): https://pmc.ncbi.nlm.nih.gov/articles/PMC8488948
- Unsupervised continuous gait-phase detection, level walking, mocap (PLOS ONE 2024): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11530039/
- Phase autoencoder for limit-cycle oscillators (Yawata et al. 2024): https://arxiv.org/abs/2403.06992
- Phase-portrait methods compared on hip angle (EPFL): https://infoscience.epfl.ch/record/306889
- Thigh phase variable problems at stair descent: https://par.nsf.gov/servlets/purl/10472018
- Adaptive oscillators and hybrids during speed changes (IEEE Access 2022): https://doaj.org/article/59b7cf6b5ab74916927ed2712fac0510
- Rotation-parameterised recurrence (RotRNN): https://arxiv.org/abs/2407.07239
