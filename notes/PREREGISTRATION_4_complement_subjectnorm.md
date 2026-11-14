# Pre-registration 4: complementarity with summary statistics (H11) and per-subject standardisation (H12)

Written 2026-10-27 before either quantity was computed. Data, splits (1-10), embeddings (runs/P_all), filters and probes as in PREREGISTRATION_camargo.md. No new training.

## H11. Do RBM embeddings and summary statistics carry complementary information?
Motivation: the summary-statistics baseline (mean/std/min/max per channel) beats the RBM under the random-forest probe on mode classification, while the RBM wins under the linear probe. If they carry different information, concatenating them should beat either alone.
- Features: canon embedding (64), statfeat (56), and their concatenation, each block standardised on the training windows before concatenation. Target and probes as H1 (4-way mode, balanced accuracy, linear and RF).
- Accepted if concat > statfeat AND concat > canon, both with Holm p < .05 over 4 contrasts (2 probes x 2 comparisons), paired over 10 splits.

## H12. Does unlabeled per-subject standardisation of embeddings help, and does the RBM lead survive it?
Motivation: subject-level variation is the main generalisation gap. Each subject's embedding columns are standardised with that subject's own mean and standard deviation, computed over all of that subject's non-static, non-artifact windows (no labels used; for held-out subjects this is a transductive, unlabeled adaptation step and is reported as such).
- Applied identically to every model (canon, canon_wp1, w0, statfeat, pca_frame, pca_win, mlp_ae, gru_ae) before the usual H1 probes.
- Accepted if (a) canon with subject-standardisation beats each of pca_frame, pca_win, mlp_ae, gru_ae with subject-standardisation, RF probe, Holm over 4, and (b) the change in canon's RF balanced accuracy from subject-standardisation is positive with p < .05 (unadjusted; this is a descriptive condition). Both must hold.
- Reported, not required: linear probe, statfeat, and the same comparison without subject-standardisation (already known from H1).

## Rules
No tuning after results. Negatives reported. Replication on AB15-AB30 and input set S are still outstanding and not claimed.
