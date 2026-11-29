# Pre-registration 22: an unsupervised streaming gait-phase estimator built on the RTRBM (development + confirmation)

Written 2026-11-28, after RESULTS_21 and before any quantity below was computed.

## Goal
Build a label-free, causal, frame-by-frame gait-phase estimator for SIT-FUSE. It should:
- beat the best label-free baseline, the adaptive oscillator on the hip angle, where that baseline fails (stair descent, transitions)
- not lose to it on level ground
- show that the learned RTRBM encoder matters by beating the same pipeline built on the raw inputs

The only labels the estimator ever uses are a sign and an offset, fit on training subjects.

## Disclosure: where the idea came from
The plan to pair the RTRBM's rotating hidden code with an oscillator-style tracker came from the per-condition descriptives of batch 21. Those were computed on the confirmation subjects AB15–AB30: RT-wp1 is better on descents and transitions, the AO is better on level ground. Camargo has no other subjects with stairs and transitions.

So the confirmation below is a test on subjects whose descriptives inspired the hypothesis, not on fresh data. To limit this:
1. Every development choice is made only on AB06–AB14, and the pattern must reappear there (selection rule, step 4).
2. The candidate set, the selection rule, the hypotheses and the margins are fixed now.
3. An external stair/ramp dataset remains the clean test, listed under "Outstanding".

## Inputs (two conditions, both fixed now)
- **P14:** the 14 joint angles of batch 21, using the existing frozen models `runs/P_all/{canon_wp1,w0}_s{1..10}`.
- **R3:** right `hip_flexion_r`, `knee_angle_r` and `ankle_angle_r`, the sagittal right leg, closer to a wearable setup.
  - New models: canon_wp1 and w0 configurations, trained exactly like batch 13's models (`cm_run.run_job` settings). That means 30 epochs with σ frozen for 15, lr 0.3, W′ lr ×1 (canon_wp1) or W′ = 0 (w0), batch 32, 64 hidden units, gradient clip 1, the same 10 split seeds and training windows, and the P scaler.
  - No learning-rate re-tuning. A diverged split is reported and dropped from that condition.

## Pipeline components (candidate set, fixed now)
**Features F** (per frame, causal):
- RT: the hidden-state probabilities of the canon_wp1 model
- RT0: the same for the w0 model
- LIN: the raw standardised frame plus first difference. Differences are divided by their training SD, as in batch 21 Amendment 2 item 7.

**Plane** (fit on the training subjects' scored frames, label-free):
- **PCA2:** the top two principal components.
- **jPCA:** the rotational plane of Churchland et al. 2012.
  - Reduce F to 6 PCs.
  - Fit the skew-symmetric M that minimises ‖Ẋ − X M‖, with Ẋ = X_t − X_{t−1}.
  - Take the plane of the eigenvector pair of M with the largest |imaginary eigenvalue|.

**Raw phase:** ψ_t = atan2 of the plane coordinates. Its direction is fixed label-free so that ψ increases on average over the training frames (mean of wrap(ψ_t − ψ_{t−1}) > 0).

**Tracker:**
- **none:** use ψ_t directly.
- **PLL:** a second-order phase-locked loop.
  - Predict: φ⁻ = φ + ω dt. Error: e = wrap(ψ_t − φ⁻).
  - Update: φ = φ⁻ + k₁ w_t e and ω ← ω + k₂ w_t e / dt.
  - Gains: k₁ = 2ζω_n dt and k₂ = (ω_n dt)², with ζ = 0.707.
  - ω starts at 2π/1.1 and is clamped to [2π·0.3, 2π·3]. The state resets at each trial start.
  - Grid: ω_n ∈ {2, 4, 8, 16} rad/s × weighting w_t ∈ {1 (unweighted), min(1, r_t / r̃)}. Here r_t is the radius of the 2-D plane coordinates and r̃ its median on the training frames.

**Calibration:** sign and offset (batch 21 Amendment 2 item 3), fit on the split's training subjects.

**Comparator:** the AO on the right hip angle, with batch 21's frozen gains (τ_ω = 4, τ_α = 2). In development it is recalibrated on each split's training subjects; in confirmation it uses batch 21's frozen calibration.

## Development protocol (AB06–AB14 only; exploratory; every run logged in `notes/DEVLOG_22.md`)
1. **Splits:** the 10 existing splits. Planes and calibration are fit on the 5 training subjects. Development scores come from the 4 held-out subjects of each split (validation and test subjects, `va_subj + te_subj`).
2. **Scoring:** the batch 21 rules: right-leg phase, every 5th frame, t ≥ 120, decision groups LG RA RD SA SD TR. The tracker runs on every frame. Errors are averaged within subject, then over subject-splits.
3. **Candidates:** every combination of F ∈ {RT, RT0, LIN} × plane ∈ {PCA2, jPCA} × tracker ∈ {none, 8 PLL settings}, for both inputs. That is 54 per input, plus the AO.
4. **Selection rule:**
   - Among the RT candidates, keep only those whose development SD and TR errors are both below the AO's development SD and TR errors.
   - From these, pick the one with the lowest development overall error. The input (P14 or R3) is part of the choice.
   - Ties within 0.05 percentage points go to the simpler option: no tracker, then PCA2, then the lower ω_n, then unweighted.
   - The **matched linear control** for the confirmation (C5) is the LIN candidate with the **same input, plane, tracker and settings** as the chosen RT candidate.
   - If no RT candidate passes the filter, development stops: no confirmation run, and the negative is reported.
5. **Freezing:** the choice is written to `experiments/camargo/ph22/frozen.json` before any AB15–AB30 quantity of the new pipeline is computed. Development may also produce library code (`UnsupervisedPhaseEstimator`). Confirmation uses that library code, after checking it matches the development code to 1e-6 on development subjects.

## Confirmation (AB15–AB30, 13 subjects; fixed now)
- **Errors:** each subject's error is averaged over the 10 splits.
- **Statistics:**
  - paired over subjects
  - subject bootstrap 95 % CI (10,000 resamples, seed 0)
  - two-sided sign-flip p (100,000, seed 1)
  - Holm over the five contrasts at α = .05

  A contrast is supported only if the Holm p < .05 and the CI lies on the predicted side. For C3 the requirement is that the upper CI bound is below the margin.
- **X** is the frozen candidate, **AO** the frozen BL\* from batch 21, **LIN** the matched linear control.

**Hypotheses:**
- **C1:** X error < AO error at stair descent (SD).
- **C2:** X error < AO error at transitions (TR).
- **C3 (non-inferiority on level ground):** X − AO at LG < +1.0 percentage point. One-sided reading: the upper 95 % bound is below 1.0. For Holm, the p is the sign-flip p of (X − AO − 1.0).
- **C4:** X error < AO error overall (decision groups pooled).
- **C5 (the learned encoder matters):** X error < LIN error overall.

**Reported, not decision-bearing:**
- all groups
- medians
- left leg
- the w0 version of X
- per-split values
- per-subject offset calibration
- streaming cost per frame
- the full development table

## Interpretation (fixed now)
- **C1, C2 and C4 supported:** "a label-free RTRBM-based estimator beats the standard label-free method overall and where it fails".
- **C3 supported as well:** "without a meaningful cost on level ground".
- **C5 decides whether the claim is about the RTRBM** or only about the plane-plus-tracker pipeline. If C5 fails, the contribution is the pipeline, and I will not claim the encoder.
- Any failure is reported as such.

## Outstanding
- External validation on a stair and ramp dataset never touched here. Candidate: the Gregg-lab continuously varying locomotion dataset (Reznick et al. 2021), subject to a local download.
- A rotation-structured W′ model (Option A's original idea) is not part of this batch. It gets its own pre-registration if this pipeline works.

## Sources
- Churchland, Cunningham, Kaufman et al. 2012, "Neural population dynamics during reaching", Nature 487:51–56 (jPCA).
- Ronsse et al. 2013, IEEE T-RO (adaptive oscillator).
- Standard second-order PLL gains: Best, *Phase-Locked Loops*.
