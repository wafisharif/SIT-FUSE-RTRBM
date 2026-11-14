# Results: per-subject standardisation (H12') and complementarity (H11') on the 13 new subjects

Protocol: PREREGISTRATION_10_frozen_revisits.md (family of two, alpha .025). Frozen models, AB15-AB30, input P, 10 splits. Code experiments/camargo/cm_rep_sn.py, cm_rep_sn_report.py; raw rep_sn.json; report rep_sn_report.txt. Code-path check: the raw (unstandardised) probe numbers of this script equal those of the replication run exactly.

## H12': NOT SUPPORTED (original negative replicates)
Mode balanced accuracy, RF probe, with per-subject standardisation (new subjects | original subjects):
canon .723 (.726), statfeat .810 (.781), pca_frame .710 (.706), pca_win .674 (.654), mlp_ae .733 (.727), gru_ae .730 (.720).
canon-sn minus each learned baseline-sn: pca_frame +.013 [-.002,+.028], pca_win +.049 [+.037,+.059] (Holm 8e-5), mlp_ae -.010 [-.025,+.004], gru_ae -.007 [-.023,+.007]. Only the window-PCA contrast passes, so the rule (all four) fails, exactly as on the original subjects. Standardisation raises canon's RF accuracy by +.059 [+.047,+.071] (original +.028), but it raises the autoencoders by about as much (+.115 each), so once each subject's offset is removed the RBM is no better than the autoencoders under RF, and the summary-statistics baseline is clearly ahead (.810 vs .723).

Exploratory (not pre-registered): under the LINEAR probe with per-subject standardisation the RBM keeps a clear lead over every learned baseline (canon-sn .804 vs pca_frame +.066, pca_win +.067, mlp_ae +.138, gru_ae +.091; all CIs exclude 0) and ties the standardised summary statistics (+.007 [-.012,+.025]). This is the same pattern as on the original subjects (canon .789 vs mlp_ae .663, gru_ae .728), so the RBM's advantage is robust to standardisation only for a linear readout.

## H11': NOT SUPPORTED (narrowly; partly positive)
Linear probe: concat(canon+statfeat) .712 vs statfeat .635 (+.078 [+.064,+.091], Holm 5e-6: pass) vs canon .692 (+.020 [+.004,+.036], Holm .052: fails at .025; original +.038). RF (reported): concat .703 is below statfeat .717 (-.014 [-.022,-.007]) and above canon (+.040 [+.031,+.049]). So the RBM adds a lot to summary statistics under a linear readout, summary statistics add only a little to the RBM, and under RF the summary statistics alone are best.

## Take-aways
1. The honest negatives replicate: subject offset explains most of the RBM's RF lead over autoencoders; summary statistics are the strongest single feature set under RF once subject offset is removed.
2. The RBM's linear-readout advantage survives per-subject standardisation (a robust, replicated, if exploratory, positive).
3. For the paper: report mode accuracy with and without per-subject standardisation, with both probes, and frame the RBM's contribution as a good linear-readout representation plus the phase/novelty results, not as universally better than autoencoders.
