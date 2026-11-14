# Pre-registration 8: follow-up to H21 (S-set repeat and time-course of the recurrence benefit)

Written 2026-11-03 after RESULTS_7_phase.md was seen (H21 supported, H22/H23 not). This is the eighth batch of tests on AB06-AB14, so the batch is one family of two with each hypothesis decided at alpha = .025 (= .05/2). No new training; saved models, splits (seeds 1-10), definitions and probes as in PREREGISTRATION_7_phase.md.

- **H21S (repeat on input set S).** Identical to H21 on the S models (joints + IMU, runs/S_all): canon_wp1 last-step hidden vs w0 last-step hidden, test R2 on sin/cos phase, paired over the 10 splits, p < .025 and the 95 % CI excluding 0. Note: same subjects, different input channels, so this is a robustness check across input sets, not an independent replication.
- **H24 (the benefit grows with accumulated history).** If the gain of canon_wp1 over w0 comes from carrying information forward through W', it must be small at early time steps (little history) and larger at late ones. For t in {2, 5, 8, 11, 14, 17, 20, 23, 26, 29} (0-based index of the frame in the window; hidden state after frames 0..t) the phase at frame t is decoded from the hidden state at t (same labels, validity rule, probe and R2 metric as H21; window validity uses the whole window as before). For each split the Spearman correlation between gain(t) = R2_canon_wp1(t) - R2_w0(t) and t is computed. Accepted if the mean of the ten per-split correlations is positive, with one-sample t-test p < .025 and bootstrap 95 % CI over splits excluding 0. Input P (primary); S is reported descriptively.

## Reported, not decision-bearing
gain at t=2 and t=29 separately; per-t R2 of both models; the same curve for canon (W' lr x0.01).

## Rules
No tuning after seeing results. Both hypotheses reported. Replication on AB15-AB30 remains outstanding (protocol in PREREGISTRATION_7_phase.md).
