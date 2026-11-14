# Pre-registration 5: a family of four new tests (H13-H15, H17), family-wise alpha

Written 2026-10-27 before any of these quantities were computed. Existing embeddings only (runs/P_all, splits 1-10, input P, T=30). Because this is the fifth batch of tests on the same dataset, the family is corrected: each hypothesis is decided at Holm-adjusted p < .0125 (= .05 / 4), with Holm applied within the hypothesis over the 4 contrasts canon vs {pca_frame, pca_win, mlp_ae, gru_ae}. The RBM is fixed in advance as canon. Statistics baseline and other RBM variants are reported only.

- **H13 clustering.** KMeans (k=4, n_init=10, random_state=0) on the standardised embeddings of the test subjects' steady windows; adjusted Rand index against the mode label. Higher is better.
- **H14 direction.** Ascent vs descent on steady ramp and stair windows (direction known), random forest (40 trees, every 4th window) trained on training subjects, balanced accuracy on test subjects.
- **H15 stability.** Linear CKA between the embeddings from different split seeds, computed on a fixed random 3000 common windows (rows of emb.npy are the same windows in every split). Score per split seed = mean CKA to the other nine seeds. Higher = more reproducible representation. PCA is deterministic up to the training subjects, so it is expected to be very stable; this test asks whether the RBM is more stable than the other learned neural models, and whether it is comparable to PCA.
- **H17 levelground speed.** Slow/normal/fast classification on steady levelground windows, random forest, balanced accuracy, trained on training subjects.

## Rules
No tuning after results; all four reported whatever the outcome. Replication on AB15-AB30 remains outstanding. Input set S is run separately (original pre-registration) and reported separately.
