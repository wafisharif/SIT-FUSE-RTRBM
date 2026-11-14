# Pre-registration, Study H: does W' help when the objective rewards it? (written 2026-10-08 BEFORE any real run; approved in scope by Nick 2026-10-08)

## Nick's scope (email 2026-10-08)
Small controlled ablation: recurrent vs non-recurrent x existing vs predictive objective, plus a persistence baseline; evaluate prediction and clustering SEPARATELY. Key comparison = recurrent vs non-recurrent under the SAME objective (not "current vs prediction-augmented"), because one-step prediction may be possible from the current frame alone (positions/velocities/activations).

## Models (experiments/signfix_rerun/pred_model.py; library untouched)
Loss = existing CD cost_t + LAM * mean_batch sum_i (v_t,i - vhat_t,i)^2, vhat_t = a + W sigmoid(b + W' h_{t-1}) (prior prediction that does not look at v_t; identical to the evaluation predictor). Gradients flow through h_{t-1} (BPTT). LAM = 0 is exactly the existing objective.
- Recurrent (R): h_t = sigmoid(W^T v_t/s^2 + b + W' h_{t-1}) (canonical state; carries all history).
- Non-recurrent (N): carried state h_{t-1} = sigmoid(W^T v_{t-1}/s^2 + b), i.e. NO W' h_{t-2} term. The prior still uses W', so N can predict from the previous frame (Nick's caveat) but cannot use history beyond one frame. Embedding for N is the time-mean of this state. Definition choice: "non-recurrent" = recurrent STATE removed, not W' removed (W'=0 cannot predict anything from v_{t-1}, so it would be a strawman; w0 results from Study F are reported as an extra reference only).
Cells: R0 (R, LAM=0), N0 (N, LAM=0), R1 (R, LAM=1), N1 (N, LAM=1). Reach data (80-dim position/velocity/activation, data/reach_fixed_biased_100), same protocol as Study F (split seeds 1-10, T=20, 64 hidden, 30 epochs, sigma frozen 15, batch 32, clip 1.0, sampled negative, StandardScaler), lr 0.3, W' lr x1. 40 runs. LAM=1 and lr=0.3 fixed now, not tuned.
References on the same test windows/t>=5: train-mean, persistence (v_{t-1}), AR(1)/AR(5)-ridge (round2_common.reference_predictors). No GRU predictor in this study.

## Hypotheses (paired t over 10 seeds, 95% bootstrap CI)
Prediction family (metric pred_skill = 1 - MSE/MSE(mean predictor)), Holm over 3:
- H-H1 R1 - N1 > 0 (recurrence helps when rewarded) [PRIMARY].
- H-H2 R1 - R0 > 0 (objective raises prediction).
- H-H3 (R1-N1) - (R0-N0) > 0 (objective makes recurrence matter more).
Clustering family (evaluated separately), Holm over 2: H-H4 R1 - N1 on probe R2 of reach_trend and vel_change (order-sensitive targets). Secondary, no claims: other probes, tv_sil, nmi_phase, test_mse, r2_median, R1 vs R0 (does the prediction term damage clustering/reconstruction?).
Claims: "recurrence useful under predictive objective" only if H-H1 Holm<.05 with CI>0. "Competitive forecaster" only if R1 pred_skill exceeds persistence (reported regardless; prior expectation from earlier rounds: persistence 0.61 and AR5 0.70 beat every RBM predictor).
Failures/divergences reported, never dropped. No retuning after results. Sensitivity (report only): LAM in {0.1, 10} on seeds 1-5 for R1 and N1 after the primary analysis.

## Open items for Nick/Wafi
- Prediction head shares W,a,b with the generative model (minimal "next-frame-weighted term"); a separate readout is a possible follow-up.
- Gait cohorts not included (scope kept small, reach has the positions/velocities/activations Nick refers to).
