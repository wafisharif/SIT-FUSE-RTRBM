# Streaming inference and the novelty monitor: user guide

Added 2026-11-05. Evidence: `RESULTS_13_streaming_phase.md`, `RESULTS_14_novelty_monitor.md`. Pre-registrations 13 and 14.

## What was added
| Where | File | Purpose |
| --- | --- | --- |
| dev repo `src/sit_fuse_rtrbm/temporal/` and fork `learnergy/models/temporal/` | `streaming.py` | `StreamingEncoder` (one frame in, one hidden state out, state carried), `RidgeReadout`, `StreamingPhaseEstimator` |
| same | `novelty.py` | `window_free_energy`, `NoveltyMonitor` (calibrated window alarm), `StreamingNoveltyScorer` (live moving-average score and alarm) |
| SIT_FUSE `src/sit_fuse/inference/` | `rtdbn_stream.py`, `rtdbn_novelty.py` | YAML-driven command-line wrappers around the above for a trained RTDBN |
Tests: dev `tests/test_streaming.py` (20), `tests/test_novelty.py` (12); fork `tests/learnergy/models/temporal/test_streaming.py`, `test_novelty.py`; SIT_FUSE `tests/test_rtdbn_stream.py` (6). The fork and dev copies are identical except for the import prefix. All changes are new files: no existing file was touched except the `NEXT_PAPER_HANDOFF.md` note.

## Streaming encoder
```python
from learnergy.models.temporal.streaming import StreamingEncoder
enc = StreamingEncoder(rtdbn_or_single_layer)   # RTRBM, RTGaussianRBM (input_normalize=False), RTVarianceGaussianRBM, RTDBN
enc.reset(1)
for frame in frames:                             # 1-D array of n_visible values, already scaled like the training data
    hidden = enc.step(frame)                     # tensor (1, n_hidden of the top layer)
```
Equals the layer-wise `forward` exactly (`enc.max_abs_difference(x)`; 0.0 on real data). Not supported (raises on construction): gated and CRBM variants, and layers with `input_normalize=True` (that normalises over a batch of frames, which a single frame cannot reproduce; train with `normalize`/`input_normalize` off and scale in preprocessing, as the pipeline already does).

## Phase estimator
```python
from learnergy.models.temporal.streaming import StreamingPhaseEstimator
est = StreamingPhaseEstimator(enc).fit(windows, phase_pct, burn_in=2)   # windows (N, T, nv), phase_pct (N, T) in 0-100, NaN allowed
est.reset(1); phase_pct, confidence = est.step(frame)
```
Median error about 2.8% of the gait cycle on unseen subjects (R2 .88); a ridge on frame + first difference is better on the replication cohort (1.95%, R2 .91), so use this when the encoder state is needed anyway, not as a claimed best phase feature.

## Novelty monitor
```python
from learnergy.models.temporal.novelty import NoveltyMonitor, StreamingNoveltyScorer
mon = NoveltyMonitor(model, quantile=0.95)
mon.calibrate(familiar_windows)          # windows (n, T, nv) from the SAME person/system you will monitor
alarms = mon.flag(new_windows)
live = StreamingNoveltyScorer(model, window=30, threshold=mon.threshold); live.reset(1)
score, alarm = live.step(frame)          # alarm only after `window` frames
```
**Calibrate on the monitored subject's own familiar data.** A threshold from other subjects gave 10-25% false alarms at a nominal 5% and 0-100% per subject (RESULTS_14); self-calibration gave 5.3% (the self-calibration result is post hoc and within-session, so confirm before relying on it).

## SIT_FUSE command line (same YAML as `pretrain_rtdbn.py`; needs `<out_dir>/encoder/rtdbn.ckpt` and `scaler.pkl`)
```
python -m sit_fuse.inference.rtdbn_stream  -y config.yaml [-e episode_003.npy ...]       # writes <out_dir>/stream/<ep>_hidden.npy
python -m sit_fuse.inference.rtdbn_novelty calibrate -y config.yaml [-e familiar_ep.npy ...]  # writes <out_dir>/encoder/novelty_threshold.json
python -m sit_fuse.inference.rtdbn_novelty score     -y config.yaml -e some_ep.npy ...       # writes <out_dir>/novelty/<ep>_novelty.npz (score, alarm)
```
Optional config block, every key optional: `streaming: {out_dir, verify, novelty: {quantile, window, threshold_path, out_dir}}`. Without `-e`, `rtdbn_stream` uses the test split (validation split if there is none) and `calibrate` uses the validation split, which is a fallback: pass the monitored subject's own familiar episodes.

## Limits found in validation
- The carried state forgets its start within about 10-20 frames, so streaming gives the same information as re-encoding the last 30 frames, at 13x lower cost (0.09 ms vs 1.15 ms per output, single thread).
- Fork issue (not changed): the fork's Bernoulli `RTRBM` has no working `forward`; `StreamingEncoder.max_abs_difference` and `RTDBN.forward` therefore fail on Bernoulli layers there (stepping itself works, and is tested against a manual reference).
- Stray empty `*.isorted` files may appear in the repos when isort is run in the sandbox; they can be deleted.
