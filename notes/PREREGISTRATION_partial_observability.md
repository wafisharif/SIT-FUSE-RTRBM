# Pre-registration: does memory help when the per-frame state is only partially observed? (written BEFORE running; 2026-10-04)

**Background.** With full observation (80 channels incl. qpos+qvel), 10-seed paired tests show no benefit from the recurrent connection (W' free vs W'=0: test-MSE difference −1.2, 95% CI [−19, +15]; no probe difference). Paper's explanation: qpos+qvel is a complete Markov state, so memory adds nothing.

**Hypothesis (H1).** If that explanation is right, removing the 20 joint-velocity channels (`qvel`, indices 20–39) from the *input* makes velocity unobservable per frame, and models with memory (RTRBM W' free, gated, CRBM-history) should encode velocity-related quantities better than their memoryless counterparts (W'=0, gated-no-memory).

**Design.** Same data, splits, seeds (1–10), training protocol, and hyperparameters as the main experiment (chosen beforehand by validation-MSE-only search on the *full* input; NOT retuned for the masked condition). Input = 60 channels (qvel dropped). Targets for probes are computed from the *full* held-out windows, so velocity quantities are never seen by the model.

**Primary endpoints (decided now):** ridge-probe R² (fit on train+val embeddings, scored on test embeddings) for
 1. `qvel_last` — the 20 joint velocities at the final frame (multi-output, uniform-average R²),
 2. `speed` — mean |qvel| over the window,
 3. `vel_change` — |mean qvel(last 5) − mean qvel(first 5)|.
Secondary: test reconstruction MSE (on the 60 observed channels), silhouette, phase/reach probes.

**Comparisons (paired by seed; paired t, Wilcoxon, bootstrap CI, Holm over the 3 primary endpoints × 3 comparisons):**
 (a) canon vs w0  (recurrent W' vs none)
 (b) gated vs gnomem (gate memory vs none)
 (c) crbm vs w0 (history-conditioned bias vs none)

**Reporting rule.** Results are reported whatever the outcome. A null result is reported as a null; no hyperparameter, metric, or comparison is added after seeing masked-condition results (additional analyses are labeled exploratory).

## RESULT (10 seeds x 5 models, run exactly as pre-registered; full table in RESULTS_partial_observability.txt)
H1 NOT supported. Holm-corrected over the 9 primary tests: no memory mechanism improves any velocity probe.
- canon vs w0: qvel_last +0.007, speed +0.003, vel_change -0.015 (all CIs span 0, Holm p=1.0).
- gated vs gnomem: qvel_last +0.005 (n.s.); speed -0.043, vel_change -0.040 (nominal p=0.065/0.032, Holm 0.46/0.25, n.s.; direction is *against* memory).
- crbm vs w0: vel_change -0.040 (Holm p=0.009, memory model WORSE); test MSE +143 (worse); qvel_last/speed n.s.
Masking removes most velocity information (speed probe R2 0.79 -> 0.28 for canon) yet recurrence does not recover it.
Caveat: hyperparameters were tuned on full input and not retuned for masked input (pre-registered); a masked-condition tuning could differ.
