# Pre-registration 13: streaming (frame-by-frame) gait-phase estimation

Written 2026-11-05, after the streaming module and its 20 unit tests passed and before any Camargo stream was evaluated. Module: `src/sit_fuse_rtrbm/temporal/streaming.py` (`StreamingEncoder`, `StreamingPhaseEstimator`). Frozen models only: `runs/P_all/{canon_wp1,w0}_s{1..10}` (input P, all modes), no retraining.

## Question
The library encodes 30-frame windows from a learned h0. A deployed system sees one frame at a time, indefinitely. Can the RTRBM hidden state be carried frame to frame, past the 30 frames it was trained on, and still decode gait phase, and does the recurrence still help in that setting?

## Data
- Test: whole trials (continuous 60 Hz streams, no windowing) of the 13 replication subjects AB15-AB30, standardised with each split's training scaler and with the same 14 joint-angle columns (DROP list of `cm_split`). Primary evaluation: the 13 new subjects. Secondary: the original test subjects of each split.
- Frames counted: frames inside 30-frame blocks flagged `steady` and not `trans` and not `static`/`bad` by the existing window rules, with a valid phase label (same gap rule as `cm_h21.phase_table`: runs of >3 zero samples are invalid). Phase at 60 Hz frame n is the 200 Hz label at sample round(n*10/3).
- Readout training (primary): the split's training windows (steady, training subjects, every 2nd window as in H21), per-frame phase targets for frames 2..29 of each window, ridge alpha 1.0 on the hidden probabilities (`StreamingPhaseEstimator.fit`, burn_in 2). Secondary ("stream-trained"): same ridge fitted on hidden states of whole training-subject trial streams, all frames >= 2.
- Position bins by frames since stream start: early = frames 2-29, mid = 30-59, late = frames >= 60.

## Estimators (all use the same ridge, same targets)
- RT-stream: canon_wp1 encoder, state carried over the whole stream.
- W0-stream: w0 encoder (W' fixed to zero), state carried (no recurrence).
- RT-reset: canon_wp1, hidden state at frame t computed from the last 30 frames started at h0 (what the library did before this module); evaluated at every 5th frame t >= 29.
- Frame-only: ridge on the standardised current frame (14 inputs).
- Frame+diff: ridge on the current frame and the first difference to the previous frame (28 inputs).
Metrics per split: phase R^2 (mean of sin and cos, as H21) and median circular error in percent of the gait cycle.

## Hypotheses (new subjects, 10 splits, paired, two-sided t on split means; Holm within the family S2-S5, alpha .05)
- S1 (exactness, no test statistic). Streaming equals `model.forward` on real test streams: max absolute hidden difference <= 1e-5 for canon_wp1 on at least 3 real trials per split (all 10 splits). Failure means a bug and stops the study.
- S2 (stability, non-inferiority). RT-stream late-bin R^2 >= early-bin R^2 - 0.02 (mean paired difference's 95% bootstrap lower bound above -0.02). Failure would mean the carried state drifts away from what the readout saw.
- S3 (recurrence helps in streaming). Late-bin R^2: RT-stream > W0-stream.
- S4 (beats memoryless). Late-bin R^2: RT-stream > Frame+diff, and RT-stream > Frame-only (two tests, in the family).
- S5 (non-inferior to resetting). Late-bin R^2: RT-stream >= RT-reset - 0.02 (lower bound of the 95% bootstrap CI of the difference above -0.02).
- S6 (latency, descriptive with a fixed bar). Mean and 99th percentile wall time of `StreamingPhaseEstimator.step` for one frame, single thread (OMP_NUM_THREADS=1), canon_wp1, 64 hidden units, 14 inputs, 2000 frames: mean < 1 ms. The bar for real-time operation at 60 Hz is 16.7 ms; reported against RT-reset (30 steps per output).
Reported regardless: all three bins for every estimator, circular error in percent of cycle, the stream-trained readout as a sensitivity analysis (not used for any verdict), original-subjects secondary results.

## Decision rules and caveats fixed in advance
- Early-bin frames carry a different state distribution from late ones (state starts at h0), so a gap between bins is expected for the window-trained readout; S2 tests whether it is small enough, and if it fails the stream-trained readout is reported as the remedy, labelled post hoc.
- Streams are whole trials; walking bouts are interleaved with transitions, which are excluded from scoring but still fed through the model (state continues through them).
- No threshold, margin or readout setting will be changed after seeing results. Negative results are reported as negative.

## Addendum A (2026-11-05): S2 redesigned after a data-availability check, before any accuracy number was computed
After the script was written, a count of scorable frames (no model output looked at) showed that no trial of either cohort has a single scorable frame within its first 60 frames: the median first scorable frame is 180 (3 s; trials begin with standing and gait initiation, which the existing window rules exclude). So the "early" (2-29) and "mid" (30-59) bins defined above are empty, and S2 as written cannot be evaluated. The intent of S2 (does carried state stay usable, and what happens when the state starts from h0?) is kept with two replacements; S1, S3-S6 are unchanged except that all stream-time bins are the ones below.
- New stream-time bins (frames since stream start): b60 = 60-299 (1-5 s), b300 = 300-599, b600 = frames >= 600 (10 s+). The old "late" bin used in S3-S5 is now "all scorable frames" (all of them are >= 60).
- S2a (long-horizon stability, non-inferiority, 2 tests): RT-stream R^2 in b300 >= R^2 in b60 - 0.02, and in b600 >= R^2 in b60 - 0.02 (lower 95% bootstrap bound of the paired difference above -0.02). Frames where fewer than 50 are available in a bin in a split are excluded and counted.
- S2b (cold start): For each contiguous run of scorable blocks of >= 150 frames, restart the model from h0 at the run's first frame (as at a real stream start in steady walking) and compare with the continuous (carried) state at the same absolute frames, using the same readout. Bins by frames since the restart: 2-29, 30-59, 60-149. Hypothesis: cold-start R^2 in bin 30-59 >= carried R^2 - 0.02 (non-inferiority, paired over splits). Descriptive: both R^2 values in all three bins and the first bin in which the cold start is within 0.02 of carried.
- Holm family for the tests: S2a (2), S2b (1), S3 (1), S4 (2), S5 (1).
