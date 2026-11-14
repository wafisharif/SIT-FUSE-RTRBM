# Results: family 6 (eight hypotheses, each decided at Holm-adjusted p < .00625)

Protocol: notes/PREREGISTRATION_6_family.md. Code: cm_e3_S.py, cm_e45_S.py, cm_f5_S.py, cm_g6.py (h19, h20), cm_g6_report.py. Raw: e3_S.json, e45_S.json, f5_S.json, g6_h19_{P,S}.json, g6_h20_{P,S}.json. Same data and 10 splits as before. No new training.

| hypothesis | key numbers | verdict at alpha .00625 |
|---|---|---|
| H9S label efficiency (5% labels, RF, S) | canon .609 vs pca_frame .542, mlp_ae .543, gru_ae .539, pca_win .440 (+.066 to +.168); Holm .0096 for three, <.0001 for pca_win | NOT SUPPORTED by the strict family rule; passes at the conventional .05 used for P (Holm .0096 < .05) |
| H11S concat canon+statfeat (S) | RF .725 vs canon .704 / statfeat .710; linear .784 vs .763 / .748; best Holm .012 (linear vs statfeat), others .16 | NOT SUPPORTED |
| H12S per-subject standardisation (S) | canon-sn beats pca_frame (+.025, Holm .0073), pca_win (+.090, <.0001), not mlp_ae (.15) or gru_ae (.15); canon's own gain +.016, p .095 | NOT SUPPORTED |
| H13S clustering ARI (S) | canon .017 vs pca_frame .113, gru_ae .078, mlp_ae .074 | NOT SUPPORTED (canon worse) |
| H14S ascent vs descent (S) | canon .986 vs statfeat .973, gru_ae .956, mlp_ae .949, pca .91-.92; Holm .0017 to .022 | NOT SUPPORTED (best nominally; 2 of 4 contrasts pass) |
| H17S levelground speed (S) | canon .541 vs statfeat .530, pca_frame .491, pca_win .471, gru_ae .454, mlp_ae .449; Holm .0012 to .043 | NOT SUPPORTED (3 of 4 contrasts pass) |
| H19 richer readout (mean+std of hidden) | linear P +.025 (Holm .014), linear S +.016 (.11), RF P +.008 (.38), RF S -.018 (.037) | NOT SUPPORTED |
| H20 arrow of time, canon_wp1 vs w0 | P: AUROC .705 vs .500 (Holm <.0001); S: .597 vs .500 (<.0001) | SUPPORTED, but trivial by construction (see below) |

## Reading H20 correctly (important)
w0 has W' = 0, so its hidden state depends only on the current frame and its free energy is order-free: AUROC is exactly .500 by construction. The test therefore cannot fail for that comparison; it is a mechanism check, not evidence that recurrence helps. Two non-trivial findings come with it:
1. The canonical model (W' learning rate x0.01) scores .502 / .501, i.e. its recurrent weights are effectively inert. This explains why canon behaves like w0 in every earlier result.
2. canon_wp1, where recurrence is allowed to learn, does encode time order (AUROC .705 on P, .597 on S), but window-PCA detects reversal better (.865 / .784) and AR(5) error is at least as good on S (.803). Recurrence is learnable but not special, and it did not translate into better terrain decoding (H4, H5).

## Summary of this batch
No hypothesis was supported in a non-trivial way at the strict family threshold. Most of the S-set variants point in the same direction as the P-set results (canon nominally best, several contrasts pass at .05, a few fail the stricter .00625), which is consistent with a modest real RBM advantage that is not large enough to clear a heavy correction on 10 splits. The clean test remains the AB15-AB30 replication.
