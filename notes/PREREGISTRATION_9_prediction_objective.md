# Pre-registration 9: a prediction-oriented training objective for the RTRBM (family of four)

Written 2026-11-03 before any model with the new objective was trained, with the pilot protocol fixed below. Motivation (RESULTS_7, RESULTS_8, RESULTS_9): the recurrent connection helps only for phase decoding, only modestly (+.02 to +.03 R^2), and the canonical reconstruction-based training gives W' little to do, because every frame can be reconstructed from the frame alone. Adding an objective that can only be satisfied by using the hidden history should give W' more to do.

## The change (one term, one hyperparameter)
Training loss = the existing per-time-step contrastive-divergence cost (unchanged) + lambda * L_pred, where L_pred = mean over batch and over t = 1..T-1 of the squared error (summed over channels) between the frame v_t and the model's own one-step-ahead prediction from the previous hidden state: v_hat_t = W^T sigmoid(W' h_{t-1} + b) + a. (This is the quantity already logged as `pe` in the evaluations.) Gradients flow into W, W', a, b and, through h_{t-1}, the earlier steps. Nothing else changes: same schedule (30 epochs, sigma frozen for 15), learning rate 0.3 (lr_choice.json), gradient clip 1.0, batch 32, data, splits, scaler. New model names: `wp1_pred` (W' trainable at the same learning rate as canon_wp1) and `w0_pred` (W' = 0 frozen: the control in which the same term cannot use history).

## Choosing lambda (mechanical, label-free, on a pilot split that is not an evaluation split)
Pilot split seed 11 (as for the learning rate), input P, `wp1_pred` for lambda in {0, 0.3, 1, 3, 10, 30}. Rule: among values whose final validation reconstruction MSE is at most 1.10 x the lambda = 0 value and whose training did not diverge, take the largest lambda. (Without the constraint the rule would always pick the largest lambda, because prediction error falls monotonically.) If none besides 0 qualifies, the study stops and is reported as a null (no model trained on the 10 evaluation splits). Lambda is fixed once and written to lam_choice.json.

## Design
Train wp1_pred and w0_pred on the 10 evaluation splits (seeds 1-10, input P, all modes), exactly like the existing models. Evaluate (i) on the 13 new subjects AB15-AB30 with the frozen-evaluation machinery (primary; these subjects played no role in designing the objective or choosing lambda) and (ii) on the original test subjects (secondary, same code as H21). Reference models canon_wp1, w0, pca_win are the existing ones.

## Hypotheses (family of four, alpha = .0125, paired over the 10 splits, evaluated on the new subjects; CI excluding 0 required)
- **H25.** wp1_pred last-step hidden state decodes gait phase better than canon_wp1 (phase protocol of PREREGISTRATION_7: ridge on sin/cos, R^2 averaged, steady windows with valid phase, last frame of the window).
- **H26.** wp1_pred decodes phase better than window PCA (pca_win, the best baseline originally; .931 on the original test subjects).
- **H27.** The recurrence effect is larger under the new objective: (wp1_pred - w0_pred) > (canon_wp1 - w0) in phase R^2 (paired difference of differences across the 10 splits).
- **H28 (non-inferiority).** Mode classification does not get worse: RF balanced accuracy of wp1_pred minus canon_wp1 has a 95 % CI lower bound above -.02 (4-way mode, steady windows, probes as in H1).

## Reported, not decision-bearing
One-step prediction error (pe) of wp1_pred / w0_pred / canon_wp1 / canon; time-course of the recurrence gain (H24-style curve); H3 novelty AUROC (free energy), H2 on S not run; linear and RF probes; the secondary evaluation on the original test subjects; the sigma values and training MSE.

## Rules
No change to the objective, lambda, or hypotheses after seeing any result. All four are reported. If training diverges for a split, that split is reported as diverged (not dropped silently) and the paired tests use the remaining splits with the number stated.
