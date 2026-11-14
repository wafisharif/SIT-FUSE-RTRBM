# Results: replication on 13 new subjects (AB15-AB30)

Protocol: notes/PREREGISTRATION_7_phase.md, "Replication protocol" and Addendum D (written before any replication quantity was computed). Data: Camargo et al. (2021), Mendeley parts 2 and 3, subjects AB15-AB21, AB23-AB25, AB27, AB28, AB30 (13 of the 22; AB22, AB26, AB29 are not in the release). Frozen models: the 10 original splits' trained RBMs and autoencoders, their scalers, and PCA/AR(5)/Mahalanobis refits on the same training windows; nothing retrained, nothing re-tuned. Test set: all non-static, non-artifact windows of the 13 new subjects (79,321 windows on input P). The original probe code (cm_analyze.py) was reused unchanged. Code: cm_rep_data.py, cm_rep.py, cm_rep_run.py, cm_rep_all.py, cm_rep_report.py (raw: experiments/camargo/rep/, report rep_report.txt, rep_verdicts.json, subject-level H21 check rep_h21subj_report.txt).

Code-path checks before looking at any new-subject result (on the ORIGINAL subjects): frozen embeddings reproduce the stored emb.npy to float16 precision for all 8 models on both inputs; novelty scores reproduce the stored fe/err/ar5/mahal arrays (relative diff < 3e-4); the whole pipeline (probes included) run on the original test subjects reproduces metrics_P.json, h3_auroc.json and e3.json (largest difference .0009).

## Verdict: every hypothesis that was supported on AB06-AB14 replicates on the new subjects

| hypothesis | original (AB06-AB14) | replication (AB15-AB30), split-paired | subject-level check |
|---|---|---|---|
| H1 mode, P (RF): canon vs 4 learned baselines | +.029 to +.104 | **+.045 to +.079**, all Holm < .003 | CIs exclude 0 (lowest +.019) |
| H1 mode, S (RF and linear) | +.083 to +.152 | **+.083 to +.134**, all Holm < 2e-6 | CIs exclude 0 (lowest +.046) |
| H2 graded, S (3 targets) | speed +.309, incline +.038, height +.131 | **speed +.529, incline +.099, height +.111**, Holm < .002 | not computed |
| H3 novelty, P (fe vs ar5, mahal_diff, pca_win) | AUROC .897 vs .638/.606/.727 | **.845 vs .541/.621/.720**, all Holm < 3e-6 | CIs exclude 0 (lowest +.078) |
| H3 novelty, S | .805 vs .544/.545/.683 | **.774 vs .548/.570/.687** | CIs exclude 0 (lowest +.063) |
| H9 label efficiency, P (5 %, RF) | +.049 to +.169 | **+.039 to +.135**, Holm < .002 | not computed |
| H21 recurrence helps phase (wp1 - w0, last step) | +.020 | **+.030 [+.020, +.040]**, p = 6e-4 | 13 of 13 subjects improve; bootstrap CI of delta R2 [+.017, +.046] |
| H24 gain grows with history (mean Spearman) | +.636 | **+.554 [+.389, +.712]**, p = 1e-4 | not computed |

Out-of-sample accuracies are a few points lower than on the original test subjects, as expected (e.g. canon RF .664 vs .698 on P; baselines drop similarly, so the margins hold). The H21 effect is larger on new subjects (+.030 vs +.020) with a gain curve of the same shape (+.019 at t=2 rising to +.031 and saturating).

## Things that are not as good as the headline, from the same replication
- Summary statistics still beat the RBM under the RF probe for mode (.717 vs .664 on P; .722 vs .680 on S), as in the original data. The RBM wins under the linear probe on P (.692 vs .635) but only ties on S.
- H3 on input P: reconstruction error of the MLP and GRU autoencoders is as good as or slightly better than free energy on the new subjects (AUROC .856 and .860 vs .845; fe minus mlp_ae -.011 [-.022, -.000], minus gru_ae -.015 [-.025, -.007]). The pre-registered H3 comparison (against AR(5), difference-Mahalanobis, window PCA) replicates clearly, but free energy has no advantage over a good autoencoder on P. On S free energy stays ahead of both autoencoders (+.030, +.042).
- H2 on P (not supported originally, not part of the replication set): with the same rule on the new subjects all three targets pass nominally (Holm .011 to .033). Reported for reference only; not claimed, because it was not pre-registered for replication.
- The 10 splits share the same 13 test subjects, so the split-paired p-values capture training-set variation only. For H1, H3 and H21 a subject-level bootstrap was added and agrees; for H2, H9 and H24 it was not computed.
- Hypotheses that failed originally (H4-H8, H10-H20, H22, H23, H21S) were not re-tested, by design.

## What this changes
The earlier caveat "nine subjects, eight batches of tests" is largely lifted for the positive findings: they hold on 13 subjects that played no role in any decision. The study can now state, as a confirmed result, that (i) RBM embeddings carry terrain, graded-condition and label-efficiency information better than same-size PCA and autoencoder embeddings, (ii) free energy detects unfamiliar terrain better than classical scores, and (iii) recurrence yields a measurable, history-dependent benefit for decoding gait phase when direction of motion is not in the input. The honest negatives (summary statistics competitive, subject standardisation closes the gap to autoencoders, recurrence otherwise null, imputation/subtle novelty/clustering failures) stand as before.
