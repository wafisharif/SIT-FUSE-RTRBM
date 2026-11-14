# Results: pre-registered family H13, H14, H15, H17 (decided at Holm-adjusted p < .0125)

Protocol: notes/PREREGISTRATION_5_family.md. Existing embeddings (AB06-AB14, input P, T=30, 10 splits). Code: experiments/camargo/cm_f5.py; raw f5.json.

| test | canon | pca_frame | pca_win | mlp_ae | gru_ae | statfeat | verdict |
|---|---|---|---|---|---|---|---|
| H13 clustering ARI (k=4) | .115 | .149 | .032 | .089 | .105 | .040 | not supported (beats pca_win only, Holm .019) |
| H14 ascent vs descent bal. acc. | .989 | .957 | .949 | .960 | .971 | .964 | not supported (best nominally everywhere; Holm .054-.079) |
| H15 CKA stability across splits | .956 | .988 | .992 | .982 | .984 | .988 | not supported (canon is LESS stable than all four, p<.0001) |
| H17 levelground speed bal. acc. | .446 | .399 | .443 | .417 | .406 | .535 | not supported (Holm .011 vs pca_frame, .013 vs gru_ae, .027 vs mlp_ae, .71 vs pca_win; chance = .33) |

Notes: unsupervised KMeans clustering of the embeddings recovers terrain mode poorly for every method (ARI <= .15), and PCA on frames is nominally best. RBM representations are less reproducible across training subject sets than PCA or autoencoders (CKA .956 vs .98-.99), which is a genuine, if modest, disadvantage worth stating in a paper. Direction (ascent vs descent) is nearly perfectly decodable (.99) from RBM embeddings but not significantly better than baselines after correction. Levelground speed is hard for every learned method (best learned .446); the summary-statistics baseline gets .535.
