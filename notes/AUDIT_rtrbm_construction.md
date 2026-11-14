# Audit of the RTRBM / RTVarianceGaussianRBM / RTDBN construction (2026-10-07)
Scripts: experiments/audit/t1..t4 (+ ckpt/). Results below are from runs in this session; nothing in src/ was changed.

## Verdict
No implementation bug found in the model math, the CD training gradient, the BPTT, or the RTDBN stacking glue. The null/weak recurrence results are NOT explained by a broken model.
They ARE partly explained by a methodology problem: hyper-parameters (lr, W' lr multiplier) were chosen by validation reconstruction MSE, which is blind to recurrence, so the "canonical" arm has almost no recurrent drive.

## What was verified (and how)
T1 Bernoulli RTRBM (nv=3, nh=3, T=4, float64, exhaustive enumeration):
 - CD surrogate with the exact negative expectation equals the autograd gradient of the exact sequence log-likelihood (BPTT through h_t = sigmoid(W^T v_t + W' h_{t-1} + b)) to 1e-16 for W, a, b, W', h0.
 - Mean of 40,000 sampled runs of the repo's own gibbs_sampling/cost code equals the exactly-computed CD-1 expectation (cosine 1.0000 for all 5 params; max|diff| <= 0.006 at MC error).
T2 RTVarianceGaussianRBM (nv=4, nh=4, T=4, float64):
 - class.energy equals brute-force free energy -log sum_h exp(-E) (2e-10); p(h|v) and mean of p(v|h) implied by the joint energy equal the class conditionals (<=3e-11); empirical std of visible_sampling = sigma.
 - Exact-ML gradient (closed-form Gaussian integral, enumeration over h) equals the surrogate with exact negatives (cosine 1.00000, all 6 params incl. sigma, W').
 - Repo CD-1 path (4e5 duplicated sequences) equals an independently-written CD-1 expectation (cosine 1.00000). CD-1 vs ML cosine at random init is 0.80-0.99 (expected: CD is biased).
 Not covered: the intentional stability guards (grad clip 1.0, sigma clamp [0.1,10], prob clamp, nan_to_num), larger sizes, the gated/CRBM variants (audited separately in tasks #149/#165/#169).
T4 RTDBN stacking (synthetic order task): layer-1 (positive-control model) direction acc 1.000; after RTDBN._encode_dataset -> layer-2 -> RTDBN.encode(): 1.000 (Gaussian layer 2) / 0.968 (Bernoulli layer 2); phase R2 0.96-0.99. The glue does not destroy information. Layer-2 Gaussian sigma goes to ~0.14 (near the 0.1 clamp) on saturated binary-like inputs: a design smell, not an error.

## Why recurrence looked absent (mechanism, measured)
 - Synthetic order task, repo CD-1 code, lr 0.3, W' lr x1: direction acc 1.000 (time-mean h), 0.915 (last h), one-step skill 0.48; same lr with W' frozen near 0: no recurrent drive (rec/vis drive std ratio 0.001). At lr 0.01 (the val-MSE-selected lr) ratio 0.004, direction at chance. => the model class and code CAN learn order; it only does when W' is trained hard, which reconstruction MSE does not reward (it is worse at lr 0.3).
 - Real IMU (Bailey, trained models): recurrent/visible drive std ratio canon_wp1 0.74-0.77, canon (W' x0.01) 0.05, w0 0. So canon is nearly w0; canon vs w0 is not a recurrence test. canon_wp1 does have strong recurrence on IMU. 70-86% of hidden activations are saturated (<0.02 or >0.98): near-binary codes.
 - Exact maximum likelihood (nh=8/10, 600/2487 Adam steps) reached persistence-level one-step skill (0.81 / 0.67-0.76) but did NOT find the direction (chance). So "CD-1 is the culprit" is NOT established; small-model exact ML in this budget also fails.
 - Study F (reach, notes/RESULTS_reach_fullrecurrence.txt, pre-registered before running): canon_wp1 vs w0 both at lr 0.3, 10 seeds. One-step skill +0.184 (Holm 6e-9) but reach_trend (+0.032, p 0.34) and vel_change (+0.016, p 0.34) not significant => PARTIAL by the pre-registered rule. Recurrence is used for prediction but does not improve the reach embeddings on the order-sensitive probes; test MSE worse (+24), silhouette lower (-0.032).

## Consequences for what we claim
 - Do NOT say "the RTRBM cannot use recurrence" or "the implementation is broken". Say: recurrence is learnable and used (prediction skill, synthetic order task, IMU drive) but gives no reliable downstream benefit on reach or on two gait cohorts.
 - The earlier statement "no effect on simulated reach (every contrast)" must be qualified: it held for canon (W' lr x0.01); with full-strength W' at lr 0.3 the prediction skill rises and the order-sensitive probes remain n.s.
 - Open (not tested): lower-lr / less-saturated training; Bernoulli-layer-2 stacks on real data; exact-ML with larger nh.
