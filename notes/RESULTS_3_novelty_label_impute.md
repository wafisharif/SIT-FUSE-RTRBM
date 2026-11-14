# Results: E1 subtle novelty (H8), E3 label efficiency (H9), E2 imputation (H10)

Protocol: notes/PREREGISTRATION_3_novelty_label_impute.md (+ Addendum 3A). AB06-AB14, input set P, T=30, 10 subject-level splits. Code: experiments/camargo/cm_e1.py, cm_e3.py + cm_e3_report.py, cm_e2.py. Raw: e1.json, e3.json, e2.json. Not done: set S, AB15-AB30 replication (needs a local download).

## H9 (label efficiency): SUPPORTED
Balanced accuracy, 4-way terrain mode, held-out subjects, probe trained on a fraction of labels (5 draws per split):

| RF probe | 1% | 5% | 20% |
|---|---|---|---|
| canon | .522 | .652 | .693 |
| pca_frame | .466 | .571 | .621 |
| pca_win | .352 | .483 | .583 |
| mlp_ae | .480 | .593 | .648 |
| gru_ae | .480 | .603 | .663 |
| statfeat | .508 | .677 | .730 |

Primary test (canon vs each learned baseline, RF, 5%, Holm over 4): pca_frame +.081, pca_win +.169, mlp_ae +.059, gru_ae +.049, all Holm p < .001. canon beats all four at 1% and 20% as well (Holm <= .013) and under the linear probe at 1% (all four, Holm <= .009).
Caveats: (i) the advantage does not widen as labels shrink (e.g. vs pca_frame +.057, +.081, +.072), so this is "better embeddings at every label budget", not a special small-label effect; (ii) under the linear probe the GRU autoencoder ties canon at 5% (+.014, Holm .28) and 20% (-.007); (iii) the summary-statistics baseline beats canon under RF at 5% (-.024, p .012) and 20% (-.037), while canon beats it at 1% (+.015, p .025, not corrected) and under the linear probe at every fraction (+.047 to +.052, p <= .002).

## H8 (subtle novelty): NOT SUPPORTED
AUROC vs levelground for the smallest incline (index 1) and smallest stair height (index 1), runs/P_lt:

| | fe | mlp_ae | gru_ae | mahal_frame | pca_win | ar5 |
|---|---|---|---|---|---|---|
| ramp 1 | .638 | .657 | .672 | .591 | .578 | .492 |
| stair 1 | .978 | .964 | .978 | .921 | .747 | .652 |

Free energy never beats the best baseline (Holm >= .37 for all six pre-registered contrasts; ramp 1 it is nominally behind both autoencoders, stair 1 it ties the GRU). It does beat AR(5) and difference-Mahalanobis (raw p <= .004) and PCA on stairs (p .0004). Smallest-incline ramp detection is poor for every method (AUROC <= .67).

## H10 (imputation): NOT SUPPORTED
RMSE on masked entries (standardized units), lower is better:

| corruption | mean fill | RBM | Gaussian cond. | masked MLP-AE | interpolation |
|---|---|---|---|---|---|
| 30% frames dropped | 1.012 | 1.001 | .043 | .344 | .067 |
| 3 of 14 channels dropped | 1.015 | .798 | .724 | .817 | n/a |

The RBM is no better than mean fill when frames are dropped and worse than every real baseline (Holm < .001). For dropped channels it beats mean fill and ties the masked MLP-AE (-.019, Holm .33) but loses to the Gaussian conditional (+.074, Holm .0003). Sanity check done: with nothing masked, the 64-unit model reconstructs at RMSE .41, i.e. it is a coarse reconstructor, so large imputation errors are a model property, not a bug in the imputation loop. This kills the "generative advantage for imputation" idea for this architecture; I would not pursue it further without a larger or differently structured model.

## Summary across all Camargo studies
Supported: H1 (mode classification, RF), H3 (free-energy novelty vs simple baselines), H9 (label-budget advantage over PCA and learned autoencoders).
Not supported: H2, H4, H5, H6, H7, H8, H10.
Recurring pattern: the RBM is a reliably better unsupervised encoder than PCA and plain autoencoders for downstream probes, usually by 3 to 8 points; it does not beat a hand-built summary-statistics baseline or the best autoencoder on every probe, and recurrence and generative imputation add nothing. A defensible next paper: "RBM embeddings are label-efficient and their free energy detects novel terrain, with honest negatives on recurrence and imputation."

## Next steps that would strengthen the positives (not done)
1. Replicate H1, H3, H9 on AB15-AB30 (download with experiments/camargo/fetch_subset.py --execute --subjects AB15 ... AB30, then convert.py). The pre-registration declares this a replication, not a rescue.
2. Run input set S (joints plus IMU), still owed by the original pre-registration.
3. Add a summary-statistics-augmented probe (embedding concatenated with statistics) as a pre-registered test of whether the two are complementary.
