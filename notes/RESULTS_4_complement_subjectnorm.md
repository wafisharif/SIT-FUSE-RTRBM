# Results: H11 (complementarity with summary statistics), H12 (per-subject standardisation)

Protocol: notes/PREREGISTRATION_4_complement_subjectnorm.md. AB06-AB14, input set P, T=30, 10 splits, embeddings from runs/P_all, no new training. Code: experiments/camargo/cm_e45.py; raw e45.json. Set S and AB15-AB30 replication still outstanding.

## H11: NOT SUPPORTED under the pre-registered rule (all four contrasts required); partly positive
Balanced accuracy, 4-way mode:

| | RF | linear |
|---|---|---|
| canon (RBM) | .698 | .758 |
| statfeat | .742 | .701 |
| concat (canon + statfeat) | .735 | .796 |

| contrast | RF diff [95% CI], Holm p | linear diff [95% CI], Holm p |
|---|---|---|
| concat - statfeat | -.007 [-.027,+.013], .54 | +.095 [+.080,+.110], <.0001 |
| concat - canon | +.037 [+.018,+.053], .008 | +.038 [+.025,+.053], .002 |

The rule needs all four to pass; the RF concat-vs-statfeat contrast does not. What is true: adding RBM features to summary statistics helps a lot under a linear probe (+.095) and adds nothing under RF; adding statistics to the RBM embedding helps under both probes (+.037 to +.038). So the two feature sets overlap substantially under RF and are complementary under a linear probe.

## H12: NOT SUPPORTED (condition (b) holds, condition (a) fails)
Per-subject standardisation (unlabeled, uses the test subject's own windows, transductive) helps nearly every encoder:

| RF probe | raw | subject-standardised |
|---|---|---|
| canon | .698 | .726 |
| w0 | .689 | .729 |
| statfeat | .742 | .781 |
| pca_frame | .639 | .706 |
| pca_win | .594 | .654 |
| mlp_ae | .657 | .727 |
| gru_ae | .669 | .720 |

(b) canon gains +.028 [+.009,+.044], p .015: holds. (a) With standardisation the canon lead over the learned baselines shrinks: vs pca_win +.072 (Holm .0004), vs pca_frame +.021 (Holm .32), vs mlp_ae -.001, vs gru_ae +.006 (Holm 1.0). Subject standardisation closes most of the gap the RBM had over the autoencoders, and statfeat remains ahead (canon-sn minus statfeat-sn -.055, p .007). Under the linear probe the standardisation hurts mlp_ae (.745 to .663) and gru_ae (.771 to .728) but helps the RBM (.758 to .789).

## Honest reading
Much of the H1/H9 advantage over autoencoders is subject-level offset that a simple unlabeled per-subject standardisation also removes; the RBM's remaining lead is over PCA. Practical recommendation for any paper: report results both with and without per-subject standardisation, and include summary-statistics + embedding concatenation as the strongest practical feature set (linear probe: .796, best of everything tested for mode classification).
