# Pre-registration 10: frozen-model revisits on the 13 replication subjects (per-subject standardisation, complementarity)

Written 2026-11-03 before any of these quantities were computed on AB15-AB30. Frozen models as in the replication (PREREGISTRATION_7_phase.md, Addendum D). Family of two: each hypothesis decided at alpha = .025 (Holm within hypothesis, paired over the 10 splits, input P). These are revisits of two earlier tests on the original subjects (H11, H12) that were not supported under their strict pre-registered rules; the new subjects are the first fresh data to see them.

- **H12' (per-subject standardisation).** Each subject's embedding columns are standardised with that subject's own mean and standard deviation, computed over ALL of that subject's non-static, non-artifact windows (labels never used; transductive for test subjects), for every model, training subjects included, exactly as in cm_e45.py. RF probe on mode (steady windows). Accepted if canon-sn beats each of pca_frame-sn, pca_win-sn, mlp_ae-sn, gru_ae-sn with Holm p < .025 over 4 contrasts (same rule as the original H12(a); the original also required canon's gain from standardisation to be positive, reported here too but not required).
- **H11' (complementarity, linear probe).** Concatenation of canon (64 dims) and statfeat (56 dims), each block standardised with training windows, vs statfeat alone and vs canon alone, linear probe on mode (balanced accuracy). Accepted if both contrasts have Holm p < .025 (the RF contrasts are reported, not required: they failed originally).

## Reported, not decision-bearing
RF and linear for all models with and without standardisation; the standardisation gain for canon and every baseline; concat under RF.

## Rules
No tuning after seeing results; both reported. A "not supported" outcome is reported as such.
