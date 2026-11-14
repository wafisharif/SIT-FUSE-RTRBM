# Pre-registration: is the RTRBM/RTDBN encoder useful inside the SIT-FUSE pipeline? (written BEFORE any run)

Date written: 2026-10-06. Motivation: round 1/2 found no benefit of the recurrent weights W' under reconstruction-trained, k-means-evaluated embeddings. SIT-FUSE's actual use is a frozen encoder followed by an IIC clustering head. This study asks whether, in that pipeline, an RTDBN encoder yields better clusters than non-temporal or non-RBM encoders. All outcomes will be reported, whatever they are.

## Design
Same pipeline for every encoder: frozen encoder -> 64-d window embedding (mean-pooled over the T=20 frames) -> SIT-FUSE `RTDBN_DC` IIC head (num_classes 10, lambda 3, noise sd 0.01, lr 0.001, batch 32, 30 epochs, identical head code, CPU). Data: simulated reach (`reach_fixed_biased_100`, 100 episodes) with the round-1 protocol (70/15/15 episode split by seed, StandardScaler fit on train, T=20 windows), seeds 1-10. Encoders:
1. RTDBN, canonical (W' lr x0.01) -- the model under test
2. RTDBN with W'=0 (frame-wise variance-Gaussian RBM; the non-temporal DBN control)
3. RTDBN with W' trained at the W learning rate (canon_wp1)
4. Gated RTRBM
5. PCA, frame-wise, 64 comps (mean-pooled)
6. PCA on flattened window, 64 comps
7. Frame-wise MLP autoencoder
8. Causal GRU autoencoder
Encoders 1-4 use the learning rates already selected by validation reconstruction MSE (round 1); 5-8 use the round-2 baseline settings. No encoder hyperparameter is tuned toward the clustering metric. The IIC head is identical and untuned for all.

## Outcomes (fixed in advance)
Primary: NMI between IIC hard cluster assignment and decile bins of within-episode phase (the "phase" label used elsewhere), on held-out TEST windows. Secondary (each its own family): NMI vs terciles of speed (mean |joint velocity|) and of reach-trend; number of non-empty clusters (usage out of 10); stability = ARI between two IIC heads trained with different head seeds on the same frozen encoder (same encoder seed); test IIC loss. Walk gait-phase (`gait_phase/`) is NOT used as a success criterion because round-0 evaluation showed even raw kinematics decode phase only weakly.
Statistics: paired by seed (10 seeds), paired t, Wilcoxon, bootstrap 95% CI, Holm within the family of 8 contrasts (RTDBN canonical vs each other encoder), effect sizes.

## Hypotheses (directional, results reported either way)
H1: RTDBN canonical has higher phase-NMI than the W'=0 encoder (does memory help in the pipeline?). Expectation from earlier rounds: no difference.
H2: RTDBN canonical has higher phase-NMI than PCA/AE baselines. Expectation: not supported (baselines reconstruct and probe better).
Decision rule for claiming "useful in SIT-FUSE": canonical RTDBN must beat BOTH W'=0 and the best baseline on the primary outcome with Holm p<0.05 and a bootstrap CI excluding 0. Otherwise the paper will say it was not demonstrated.

## Caveats stated now
IIC clusters the mean-pooled embedding, so temporal order is already discarded at pooling; this can mask any benefit of memory. The head is shared, but IIC may collapse differently on different embedding scales (reported via cluster usage, not corrected). 100-episode data only; a 1000-episode arm only if time permits.

## ADDENDUM A (written after building the runner and one smoke run of canon seed 1, before any 10-seed result was examined)
1. The IIC head is re-implemented in plain PyTorch (`experiments/signfix_rerun/sf_head.py`) from SIT-FUSE's own `MultiPrototypes` and `IID_loss` with the `RTDBN_DC` recipe (AdamW, OneCycleLR, grad-clip 1.0, 30 epochs, batch 32, lambda 3, noise sd 0.01), so that all eight encoders can be run from saved embeddings. Equivalence check against the real `RTDBN_DC` LightningModule (`sf_equiv_check.py`, canon seed 1, head seeds 0-2): test NMI vs phase 0.210 / 0.262 / 0.246 (Lightning) vs 0.234 / 0.272 / 0.251 (mine), 10/10 clusters used in all six; the two implementations agree within head-seed variation.
2. Input scaling: the head's first layer is a LayerNorm but the augmentation noise (sd 0.01) is added before it, so the effective noise depends on embedding scale. Primary analysis ("z") z-scores each embedding dimension with train statistics for every encoder; secondary ("raw") feeds embeddings unscaled, as SIT-FUSE does. Both are run for all encoders; primary is z.
3. Added control `rawmean`: the time-mean of the standardised raw frames (80-d), no learned encoder. An encoder that cannot beat it adds nothing.
4. Two IIC head seeds (0, 1) per encoder seed; NMIs are averaged over the two before the paired tests; stability = ARI between the two heads' test assignments.
5. Embeddings are the 64-d mean-pooled encoder outputs saved by the earlier runs (stored as float16, so values carry ~3 significant digits). The head is trained on the TRAIN-episode windows only (first 9240 of the saved train+val rows); labels: phase deciles, and speed / reach-trend terciles with cutoffs from the train windows. As a reference we also report k-means (k=10) NMI on the same inputs.
6. canon_wp1 on the real data exists for seeds 1-5 only; seeds 6-10 are being trained with the same configuration (lr 1.0, W' lr x1) before the head runs. Gated, canonical and W'=0 use the round-1 runs of seeds 1-10.
7. Family for Holm: the 8 contrasts "canonical RTDBN vs each of the other seven encoders and the rawmean control" (W'=0, W' lr x1, gated, frame-wise PCA, window PCA, MLP-AE, GRU-AE, rawmean) on the primary outcome (phase NMI, z input). Secondary outcomes and the raw-input variant are reported with the same contrasts, Holm-adjusted within each outcome.

## RESULT OF THE PRE-REGISTERED STUDY (recorded before Round B was designed; full tables in notes/RESULTS_sitfuse_pipeline.txt)
Primary (z-scored input, phase NMI, 10 seeds): canonical 0.270, W'=0 0.263, W' lr x1 0.294, gated 0.260, frame-wise PCA 0.138, window PCA 0.109, MLP-AE 0.282, GRU-AE 0.275, raw time-mean 0.259. Canonical vs W'=0: +0.007, 95% CI [-0.003,+0.018], Holm p=0.52. Canonical vs best baseline (MLP-AE): -0.013, Holm p=0.29. The decision rule was NOT met: RTDBN was not shown to be useful in the SIT-FUSE pipeline as specified. Observations: (i) all learned encoders and the no-encoder control sit within about 0.03 NMI of each other on raw input (0.27-0.31); (ii) PCA scores are hurt by z-scoring (equalising noise components), so the raw-input arm is the fairer one for PCA; (iii) the IIC head is unstable across head seeds (stability ARI ~0.3-0.4).

## ADDENDUM B (Round B, EXPLORATORY; designed after seeing the result above; no encoder or head hyperparameter is tuned toward a result)
Diagnosis from the literature and the design: IIC (Ji et al. 2019) maximises mutual information between paired samples that share semantics. SIT-FUSE's recipe makes the pair by adding Gaussian noise of sd 0.01 to the embedding, a near-identity "augmentation" that carries no temporal or semantic invariance, so the learned partition is mostly an equal-size entropy-regularised partition of whichever geometry the embedding has. That would make every encoder look the same. For time series, temporal neighbours are a standard source of positive pairs (e.g. DynaCL, Deep Temporal Contrastive Clustering). Round B therefore re-runs the identical head with the positive pair defined as the embedding of the window shifted by K=5 frames within the same episode (K fixed a priori, never varied; no additive noise); everything else (head, optimiser, 30 epochs, lambda 3, two head seeds, z-scored input, 10 seeds, 9 inputs, same metrics, same Holm family) is unchanged. In addition, a supervised calibration: a multinomial logistic probe on the same z-scored embeddings predicting phase deciles, reporting test accuracy and NMI, to show how much phase information each embedding contains at all (upper bound for any clustering). These are reported as exploratory, as a diagnosis of why the specified pipeline does not separate encoders, and not as a replacement for the primary result above.
