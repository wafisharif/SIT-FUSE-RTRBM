# Results: H21S and H24 (follow-up to the gait-phase result)

Protocol: notes/PREREGISTRATION_8_phase_followup.md (written after RESULTS_7_phase.md was seen; family of two, alpha .025). AB06-AB14, 10 splits, saved models, no new training. Code: cm_h21.py (INP=S), cm_h24.py, cm_h24_report.py; raw h21_S.json, h24.json, h24_S.json; text reports h21_report_S.txt, h24_report.txt, h24_report_S.txt.

## H21S: NOT SUPPORTED. On joints + IMU the recurrent advantage disappears
canon_wp1 last-step hidden .911 vs w0 .914: difference -.003 [-.006, -.000], p = .062. With the IMU channels (which contain angular velocity and acceleration, i.e. the direction of motion directly) the frame-wise model already has what recurrence would supply, so W' has nothing to add. This fits the mechanism proposed for H21 and is a boundary condition on it, not a failure of the idea: recurrence helps when direction of motion is not in the input.

## H24: SUPPORTED (input P). The benefit accumulates with history
Test R2 for phase decoded at frame t from the hidden state at t (mean of 10 splits):

| t (0-based frame) | 2 | 5 | 8 | 11 | 14 | 17 | 20 | 23 | 26 | 29 |
|---|---|---|---|---|---|---|---|---|---|---|
| canon_wp1 | .905 | .909 | .911 | .911 | .910 | .910 | .911 | .913 | .913 | .913 |
| w0 | .895 | .895 | .894 | .893 | .891 | .890 | .891 | .893 | .893 | .893 |
| gain (wp1 - w0) | +.010 | +.014 | +.017 | +.018 | +.019 | +.020 | +.020 | +.020 | +.020 | +.020 |
| gain, canon (W' lr x0.01) - w0 | .000 | +.001 | +.002 | +.002 | +.003 | +.004 | +.004 | +.002 | +.002 | +.001 |

Per-split Spearman correlation of gain with t: mean +.636, 95 % CI [+.462, +.785], one-sample p = 5.0e-5 (nine of ten splits strongly positive, one at .04). The gain doubles from t = 2 to t >= 17 (+.010 to +.020, difference +.010 [+.007, +.013]) and then saturates, which means the useful history is about 10-15 frames (0.17-0.25 s). Caveat: the gain is already +.010 at t = 2 (three frames of history), so part of the wp1-w0 difference is not history (the two models also differ in how they were trained, and wp1 starts from a learned h0), and the correlation is over a saturating curve. The canonical model (canon) shows no such growth.

On S (descriptive) the gain is about zero and slightly negative with t (-.001 at t = 2 to -.003 at t = 29), consistent with H21S.

## Take-aways
1. The recurrent connection helps in a regime where the mechanism predicts it should (direction-of-motion information absent from the input, time-resolved readout, freely trainable W'), grows with the amount of history, and disappears when the input already carries velocity (IMU). That is a coherent, partly pre-registered account, and the first one in this project in which recurrence is not null.
2. It is small (+.02 R2), linear-readout dependent, and window PCA decodes phase better than any RBM variant, so this is evidence about what recurrence does, not a performance win over simple baselines.
3. All of this is on nine subjects and the eighth batch of tests on them; AB15-AB30 replication is the gate.
