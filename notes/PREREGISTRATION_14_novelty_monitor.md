# Pre-registration 14: calibrated free-energy novelty monitor (windows and live streams)

Written 2026-11-05, after `novelty.py` and its 12 unit tests passed and before any Camargo novelty monitor was calibrated or evaluated. Module: `src/sit_fuse_rtrbm/temporal/novelty.py` (`NoveltyMonitor`, `StreamingNoveltyScorer`). Frozen models only: `runs/P_lt/*_s{1..10}` (trained on levelground + treadmill only). Familiar = levelground/treadmill; novel = ramp and stair. Free energy was already shown to separate these (H3, AUROC); this study asks the deployment question: can a single threshold chosen without any novel data raise alarms at a controlled rate?

## Procedure
- Calibration set per split: familiar (modes 0,1), steady, non-static windows of the split's validation subjects (never trained on). Threshold = 95th percentile of their window free-energy scores (`NoveltyMonitor.calibrate`, quantile 0.95; nominal false-alarm rate 0.05).
- Test sets: (a) original test subjects of the split; (b) the 13 replication subjects AB15-AB30 (primary, external). Familiar test windows: modes 0,1, steady, non-static; novel: modes 2,3, steady, non-static.
- Baseline scores, each calibrated identically (95th percentile on the same calibration windows): Mahalanobis on raw frames, AR(5) one-step error, PCA reconstruction error, GRU-AE reconstruction error (`Frozen.score`).
- Streaming: `StreamingNoveltyScorer(window=30)` over whole trials (state carried, no resets); its threshold = 95th percentile of its own moving-average scores on the validation subjects' familiar trial streams (frames >= 30). Alarm frames evaluated on steady non-static 30-frame blocks of test trials.

## Hypotheses (10 splits, paired over splits, alpha .05, Holm within each family)
- N1 (calibration transfer, window level, primary = new subjects). Mean false-alarm rate (FPR) of the free-energy monitor on familiar test windows lies in [0.03, 0.10], and the same holds for the original test subjects. Both are reported with per-split ranges. Failure is a finding about between-subject threshold transfer, not to be repaired silently.
- N2 (detection, window level, new subjects). True-alarm rate (TPR) of the free-energy monitor on novel windows exceeds that of each of Mahalanobis-frame, AR(5), PCA-recon (family of three; directional, as the AUROC ordering in H3). GRU-AE is reported but not tested (H3 found it tied).
- N3 (streaming vs window, new subjects). Frame-level AUROC (familiar vs novel steady blocks) of the streaming moving-average score is within 0.03 of the window-level AUROC of the same split (non-inferiority; 95% bootstrap lower bound of difference above -0.03).
- N4 (streaming alarm behaviour, new subjects). With the streaming threshold, alarm fraction on novel blocks exceeds the alarm fraction on familiar blocks (paired, one test), and familiar-block alarm fraction lies in [0.03, 0.10].
- N5 (per-trial detection, descriptive). For each novel test trial: whether an alarm occurs in steady blocks; for each familiar trial: whether any alarm occurs; alarms per minute on familiar trials. No test, reported for operating insight.
Reported regardless: FPR, TPR and AUROC per method; ramp vs stair separately; per-split FPR distribution; the sensitivity of FPR to the calibration quantile (0.90, 0.95, 0.99) as an annex.

## Caveats fixed in advance
- Ramp-vs-level separation can be trivially posture-driven (H3 note); Mahalanobis-frame is included precisely because of that. A tie or loss against it is a legitimate outcome.
- Windows from the same subject are not independent; verdicts use split-level means, and FPR per subject is also reported.
- Streaming calibration uses streaming scores, so N3/N4 do not test the window threshold on streams.
- No threshold, quantile or window length will be changed after seeing results.
