# Handoff: resume the terrain study and write the next paper

Status as of 2026-10-27. Parked deliberately; pick up when ready to run more studies and write the paper. Nothing here needs to be redone.

## Where things stand
Real-data study on Camargo et al. (2021), subjects AB06-AB14, 10 subject-level splits, all pre-registered. Results by hypothesis:

| hypothesis | P (joints) | S (joints + IMU) |
|---|---|---|
| H1 terrain mode | supported (RF probe) | supported (RF + linear) |
| H2 graded condition | not supported | supported |
| H3 free-energy novelty | supported | supported (also beats AEs, exploratory) |
| H4 recurrence | not supported | not supported |
| H5/H6 longer windows | not supported | not run |
| H7 held-out terrain levels | not supported | not run |
| H8 subtle novelty | not supported | not run |
| H9 label efficiency | supported | not run |
| H10 imputation | not supported | not run |
| H11 complementarity | not supported (strict rule); concat helps under linear probe | not run |
| H12 per-subject standardisation | not supported | not run |
| H13/H14/H15/H17 family (alpha .0125) | all not supported | not run |

Headline for a paper: RBM embeddings integrate joint and IMU channels better than same-size PCA and autoencoders, are label-efficient, and their free energy detects unfamiliar terrain. Honest negatives: recurrence adds nothing (four tests), imputation fails, RBM embeddings are less reproducible across training sets than PCA/AEs, per-subject standardisation removes much of the lead over autoencoders, and the summary-statistics baseline stays competitive.

## Added 2026-10-28 (family 6, notes/RESULTS_6_family.md)
S-set versions of H9, H11-H14, H17, richer readout (H19) and arrow-of-time (H20) were run under a stricter family threshold (.00625). Nothing non-trivially supported; H9S missed narrowly (Holm .0096). New mechanism finding: the canonical model's recurrent weights are inert (arrow-of-time AUROC .50, same as W'=0), while canon_wp1 does learn time order (.70 on P) without any terrain benefit.

## First things to do when resuming
1. Replicate on new subjects (the gate before any firm claim). Locally in PowerShell, from experiments/camargo: `python fetch_subset.py --subjects AB15 AB16 ... AB30 --execute`, then tell Claude to convert (convert.py) and rerun the P and S stages on them as a pre-declared replication (extending the subject set is allowed by the pre-registration only as a replication, not to rescue a result).
2. Run the S-set versions of H8, H9, H11, H12 and H13-H17 (cheap, embeddings already exist in runs/S_all and runs/S_lt) as pre-registered additions.
3. Decide the paper's differentiation from the TMLR paper (TMLR = method + recurrence ablation; this paper = real-data terrain study, label efficiency, novelty detection, honest recurrence nulls).
4. Optional integration with Rep_Taxonomy (Nick's repo) near year end.

## Where everything is (all under C:\Users\wafis\Documents\SIT-FUSE-RTRBM)
- Pre-registrations: notes/PREREGISTRATION_camargo.md, PREREGISTRATION_longseq_terrain.md, PREREGISTRATION_3_novelty_label_impute.md, PREREGISTRATION_4_complement_subjectnorm.md, PREREGISTRATION_5_family.md
- Results: notes/RESULTS_camargo.md, RESULTS_longseq_terrain.md, RESULTS_3_novelty_label_impute.md, RESULTS_4_complement_subjectnorm.md, RESULTS_5_family.md, RESULTS_S_input.md
- Code: experiments/camargo/ (cm_queue.py stages P_all, P_lt, S_all, S_lt; cm_metrics.py + cm_report.py for H1/H2/H4; cm_h3.py [P|S]; cm_longseq.py; cm_e1/e2/e3.py; cm_e45.py; cm_f5.py; cm_h7.py), trained models and embeddings in experiments/camargo/runs/
- Reusable package functions: src/sit_fuse_rtrbm/utils/analysis.py (window_scores, mean_field_impute, auroc, stratified_fraction) with tests in tests/test_analysis_utils.py
- Earlier docs: docs/EXTENSION_OUTLINE_and_VENUES.md, docs/MEETING_SCRIPT_nick*.md

## Practical notes for the next session
- Sandbox: 2 CPU cores, each call killed near 178 s, background jobs do not persist; all queues are resumable (rerun the same command until "0 pending").
- Window caches live in /tmp and may need rebuilding (a few minutes).
- Pending older tasks: PLOS template conversion, paper rewrite with TMLR-differentiation framing, work-plan compliance audit, hyperparameter robustness.
- Multiple testing: this dataset has now had five batches of tests. New tests on the same subjects should be corrected as a family, and the AB15-AB30 replication is the clean test.

## Added 2026-11-03 (batch 7, notes/RESULTS_7_phase.md, alpha .0167)
Gait phase decoded from the gcLeft labels (never used before). H21 supported: recurrence (canon_wp1) beats W'=0 on last-step hidden state, +.020 R2 (CI .016-.025), positive in all 10 splits; shrinks to +.005 with a random-forest probe; canon (W' lr x0.01) shows none. H22 not supported (window PCA .931 beats canon_wp1 .913). H23 (cross-terrain generalisation of the phase code) not supported after Holm (.036). Also: AB15-AB30 data are in Mendeley parts 2 and 3 (13 subjects exist: AB15-21, AB23-25, AB27, AB28, AB30); fetch_subset.py now has their URLs; the sandbox cannot download (HTTP 403), so run the fetch locally. Replication protocol (frozen models, no retuning) is at the end of PREREGISTRATION_7_phase.md.
Batch 8 (notes/RESULTS_8_phase_followup.md, alpha .025): H24 supported (the wp1-minus-w0 phase-decoding gain grows with time step, from +.010 at t=2 to +.020 at t>=17; mean Spearman +.636, p 5e-5). H21S not supported (on joints+IMU the gain is about zero, -.003; the IMU already carries velocity). So recurrence helps only when direction of motion is absent from the input.

## Added 2026-11-03 (replication done, notes/RESULTS_9_replication.md)
AB15-AB30 (13 subjects) downloaded and converted; frozen-model replication run per PREREGISTRATION_7 Addendum D. All eight supported hypotheses replicate: H1 (P, S), H2 (S), H3 (P, S), H9 (P), H21 (+.030, 13 of 13 subjects improve), H24. Caveats listed in the note (summary stats still ahead under RF; on P autoencoder reconstruction error is as good as free energy; subject-level bootstrap only for H1, H3, H21). Next options: (a) write the real-data study up (confirmed claims only), (b) a prediction-oriented training objective to give W' more to do, (c) per-subject standardisation on the new subjects, (d) multi-layer RTDBN on this data.



## Batches 9 and 10 (added 2026-11-03)
- Batch 10 (frozen revisits on AB15-AB30): H12' and H11' not supported; the original negatives replicate; linear-probe RBM advantage survives per-subject standardisation (exploratory). See RESULTS_10_frozen_revisits.md.
- Batch 9 (prediction objective, lambda = 30 chosen by the mechanical pilot): all four hypotheses (H25-H28) not supported; pe halves but phase R2 and mode accuracy do not improve. See RESULTS_9b_prediction_objective.md.
- Still open: subject-level bootstrap checks for H2, H9, H24 replication (#198).
- Subject-level checks (#198) done: RESULTS_9c_subject_level_checks.md. H9 and H24 subject-robust; H2(S) robust for speed and incline, not height.

## Batches 11 and 12 (2026-11-04)
- Batch 11 (phase forecasting, RESULTS_11): recurrence gain persists to 333 ms ahead (+.020) but does not grow with horizon in absolute terms (F1 not supported); RBM hidden state far better than AE embeddings for forecasting (+.20 at 333 ms) but window PCA is better (F3 not supported). Exploratory: gain is a constant ~18% of the headroom up to 333 ms.
- Batch 12/12b (velocity dose-response, RESULTS_12, RESULTS_12b): giving velocity channels removes the recurrence gain, in a graded way (trend supported), not so with same-size shuffled channels; w0 gains what recurrence loses. Caveat: ceiling effect not excluded.

## Batches 13 and 14: streaming phase estimator and novelty monitor (2026-11-05)
- New library code (dev repo `src/sit_fuse_rtrbm/temporal/streaming.py`, `novelty.py`; same files in the learnergy fork as `learnergy/models/temporal/streaming.py`, `novelty.py`; SIT_FUSE `src/sit_fuse/inference/rtdbn_stream.py`, `rtdbn_novelty.py`). Guide: `STREAMING_AND_NOVELTY_GUIDE.md`. Nothing committed.
- Batch 13 (RESULTS_13): streaming equals forward exactly (diff 0.0), 0.086 ms/frame; recurrence still helps in streaming (+.031 R2 over W'=0); beats a frame-only ridge (+.026) but NOT frame + first difference (.909 vs .878 on the new subjects; tie on original subjects). Carried state forgets its start within ~10-20 frames (streaming = re-encoding last 30 frames, 13x cheaper). Pre-registered S2 was redesigned (Addendum A) because no trial has scorable frames in its first 60 frames.
- Batch 14 (RESULTS_14): free-energy monitor catches ramps/stairs (TPR .80 at the calibrated threshold, AUROC .89 new / .94 original) but the 95% threshold from two other subjects does not transfer (FPR .25 new, .10 original; 0-100% per subject). N1 and N4 not supported. Post hoc: self-calibration on the monitored subject's own familiar trials gives FPR .053 (all subject-splits within 3-10%), TPR .74. To be pre-registered and confirmed on a separate session.
- Fork finding (not changed): `learnergy.models.temporal.rtrbm.RTRBM` (Bernoulli) has no `forward` in the fork (inherits `RBM.forward`, which calls `hidden_sampling(x)` without `h_prev` and raises TypeError); the dev repo's RTRBM has one. `RTDBN.forward` with Bernoulli layers will fail for the same reason.
