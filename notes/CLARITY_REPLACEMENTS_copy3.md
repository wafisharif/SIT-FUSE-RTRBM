# Unclear sentences: replacements for your coloured copy (Copy_(3))

Each FIND occurs exactly once in your current main.tex and no two overlap, so the order does not matter. With all 27 applied, the paper compiles with no errors, undefined references or overfull boxes, and the colour wrappers stay balanced. No numbers or claims change; only wording.

## Contents

1. §3.9, first paragraph (your example) — "averaged over subjects" dangles
2. Abstract — "which also transfers" could refer to the labels or the clusters
3. Abstract — "This gain" follows a sentence about a loss, and the last clause switches subject mid-sentence
4. §1 Introduction, fourth paragraph — "requires care in how we train the variance" is vague
5. §1 Introduction, paragraph after Figure 1 — "classify walking speed ... against baselines" reads as classifying against the baselines
6. §1 Introduction, contributions paragraph — the probe classifies walking speed, not the embeddings
7. §2.4 Training — "which was 1.0 ..." refers back across a long parenthesis
8. §2.4 Training — "this secondary choice used some labels" is unclear about what used which labels
9. §2.7 Data — "before pooling" does not say what is pooled
10. §2.9 Real Gait Data — "training-free baseline" is its first mention and is not named
11. §2.10 Uncertainty — "subjects (episodes)" does not say that episodes are the reach units
12. §3.2 RTDBN Embeddings, first sentence — "applying the RTDBN to embeddings" mixes up the encoder and the clustering
13. §3.2, cluster description paragraph — "kinematic reading" is unclear, the population mean is attached to the wrong number, and there is a stray period before the figure reference
14. §3.3 Test Split Generalization — "With the same procedure on both sets" adds nothing a reader can use
15. §3.4 W'=0 ablation, first sentence — the appended "whether ..." clause is hard to parse
16. §3.6 Temporal-Order Diagnostic, first paragraph — "We confirm ... by construction" mixes two claims
17. §3.6, training-shuffle paragraph (1x model) — "all other windows" does not say which windows
18. §3.6, canonical training-shuffle paragraph — "in point estimate" dangles and the two percentages are not matched to probes
19. §3.8 Comparison with Non-RBM Baselines — "probes for the reach quantities" is vague; the significant difference is on the reach-trend probe
20. §3.9, first sentence — Table 5 shows every encoder, not only the two RTRBMs
21. §3.9, Learned variance versus recurrence — "without it" could refer to the recurrent model
22. §3.10 Overlap paragraph — "both are" leaves the reader to fill in what they are
23. §3.10, third bullet — "against 0.0013" reads as a comparison of two groups
24. §3.10, fourth bullet — same as above
25. §3.10, after the bullets — "is within it" is unclear
26. §4 Discussion, third paragraph — "Instead," has nothing to contrast with
27. §5 Conclusion — "carry a reading in terms of" is unclear

## 1. §3.9, first paragraph (your example)

Problem: "averaged over subjects" dangles.

FIND:
```latex
and averaged over subjects the summary statistics stay highest in every cohort and probe.}
```

REPLACE WITH:
```latex
and when averaged over subjects, the summary statistics remain the most accurate encoder in every cohort and probe.}
```

## 2. Abstract

Problem: "which also transfers" could refer to the labels or the clusters.

FIND:
```latex
Clustering the embeddings recovers movement structure tied to progress toward the target without any labels, which also transfers to unseen \RB{episodes,
```

REPLACE WITH:
```latex
Without any labels, clustering the embeddings recovers movement structure tied to progress toward the target, and this structure transfers to unseen \RB{episodes,
```

## 3. Abstract

Problem: "This gain" follows a sentence about a loss, and the last clause switches subject mid-sentence.

FIND:
```latex
\RA{gain survives shuffling the frames of each test} \RB{window but loses significance when we re-select the learning rate for each split, and the recurrent input to the hidden units is only 2--7\% as large as the input from the data.}
```

REPLACE WITH:
```latex
\RA{difference survives shuffling the frames of each test} \RB{window but loses significance when we re-select the learning rate for each split. In the trained models, the recurrent input to the hidden units is only 2--7\% as large as the input from the data.}
```

## 4. §1 Introduction, fourth paragraph

Problem: "requires care in how we train the variance" is vague.

FIND:
```latex
so we extend the model with a learned per-feature variance, which requires care in how \RA{we train} the variance \citep{cho2011improved} and improves held-out reconstruction (\S\ref{sec:modelcomp}).
```

REPLACE WITH:
```latex
so we extend the model with a learned per-feature variance. Learning the variance needs a careful training schedule \citep{cho2011improved}, and it improves held-out reconstruction (\S\ref{sec:modelcomp}).
```

## 5. §1 Introduction, paragraph after Figure 1

Problem: "classify walking speed ... against baselines" reads as classifying against the baselines.

FIND:
```latex
where \RA{we classify} walking speed in unseen subjects \RA{against PCA, autoencoder}
```

REPLACE WITH:
```latex
where \RA{we classify} walking speed in unseen subjects \RA{and compare against PCA, autoencoder}
```

## 6. §1 Introduction, contributions paragraph

Problem: the probe classifies walking speed, not the embeddings.

FIND:
```latex
On gait, a random-forest probe classifies the resulting 64-dimensional embeddings more accurately than PCA and autoencoder embeddings.
```

REPLACE WITH:
```latex
On gait, a random-forest probe predicts walking speed more accurately from the resulting 64-dimensional embeddings than from PCA and autoencoder embeddings.
```

## 7. §2.4 Training

Problem: "which was 1.0 ..." refers back across a long parenthesis.

FIND:
```latex
\RA{MSE on a single split (seed 42; \S\ref{sec:tuning} reports its overlap with the test sets and a per-split re-selection),} which was 1.0 for the canonical
```

REPLACE WITH:
```latex
\RA{MSE on a single split (seed 42; \S\ref{sec:tuning} reports its overlap with the test sets and a per-split re-selection).} The selected learning rate was 1.0 for the canonical
```

## 8. §2.4 Training

Problem: "this secondary choice used some labels" is unclear about what used which labels.

FIND:
```latex
however, this secondary choice used some labels of subjects who also appear in the reported test sets.}
```

REPLACE WITH:
```latex
however, this choice relied on the walking-speed labels of subjects who also appear in the reported test sets.}
```

## 9. §2.7 Data

Problem: "before pooling" does not say what is pooled.

FIND:
```latex
We apply a causal sliding window of length $T$ within each episode before pooling.
```

REPLACE WITH:
```latex
We cut windows of length $T$ with a causal sliding window inside each episode and then pool the windows of all episodes.
```

## 10. §2.9 Real Gait Data

Problem: "training-free baseline" is its first mention and is not named.

FIND:
```latex
The training-free \RA{baseline's} embedding is the per-channel mean
```

REPLACE WITH:
```latex
The summary-statistics baseline needs no \RA{training; its} embedding is the per-channel mean
```

## 11. §2.10 Uncertainty

Problem: "subjects (episodes)" does not say that episodes are the reach units.

FIND:
```latex
so the same subjects (episodes) recur in the test sets of several splits.
```

REPLACE WITH:
```latex
so the same subjects (or, for the reach data, episodes) recur in the test sets of several splits.
```

## 12. §3.2 RTDBN Embeddings, first sentence

Problem: "applying the RTDBN to embeddings" mixes up the encoder and the clustering.

FIND:
```latex
Applying the single-layer RTDBN ($n_h = 64$, $k = 10$) to embeddings from the frozen encoder gives 11{,}220 train+validation windows split across 10 populated clusters,
```

REPLACE WITH:
```latex
Clustering the embeddings of the frozen single-layer RTDBN ($n_h = 64$) with $k$-means ($k = 10$) places the 11{,}220 train+validation windows in 10 populated clusters,
```

## 13. §3.2, cluster description paragraph

Problem: "kinematic reading" is unclear, the population mean is attached to the wrong number, and there is a stray period before the figure reference.

FIND:
```latex
Looking at representative windows from the three largest clusters (seed 1) shows a kinematic reading organized around distance to the target and closing rate. The largest cluster (n = 2{,}174) is near the target (mean reach-error norm 0.143 m) but still closing it (falling by 0.077 m within the window, compared to a population mean reach-error norm of 0.358 m); the second (n = 1{,}370) is also near the target (0.151 m) and nearly static (falling by only 0.018 m, with the lowest mean muscle-activation norm of the three being 1.449); and the third (n = 1{,}344) is far from the target (0.597 m) and is closing slowly (0.066 m). (Figure~\ref{fig:cluster_examples}).
```

REPLACE WITH:
```latex
Representative windows from the three largest clusters (seed 1) show that the clusters differ mainly in the distance to the target and in how fast that distance closes (Figure~\ref{fig:cluster_examples}). The largest cluster (n = 2{,}174) is near the target (mean reach-error norm 0.143 m, against 0.358 m over all windows) and still closing in, with the error falling by 0.077 m within the window. The second (n = 1{,}370) is also near the target (0.151 m) but nearly static, with the error falling by only 0.018 m and the lowest mean muscle-activation norm of the three (1.449). The third (n = 1{,}344) is far from the target (0.597 m) and closing slowly (0.066 m).
```

## 14. §3.3 Test Split Generalization

Problem: "With the same procedure on both sets" adds nothing a reader can use.

FIND:
```latex
\RA{980 windows). With} the same procedure on both sets, \RA{held-out reconstruction MSE} is
```

REPLACE WITH:
```latex
\RA{980 windows).} \RA{Held-out reconstruction MSE} is
```

## 15. §3.4 W'=0 ablation, first sentence

Problem: the appended "whether ..." clause is hard to parse.

FIND:
```latex
not test the paper's central premise directly, whether the recurrent connection $\mathbf{W}'$ improves the representation.
```

REPLACE WITH:
```latex
not directly test the paper's central premise, which is that the recurrent connection $\mathbf{W}'$ improves the representation.
```

## 16. §3.6 Temporal-Order Diagnostic, first paragraph

Problem: "We confirm ... by construction" mixes two claims.

FIND:
```latex
We confirm that an encoder without recurrence and with a permutation-invariant window summary (a time mean or per-channel statistics) cannot see the shuffle by construction.
```

REPLACE WITH:
```latex
By construction, the shuffle cannot affect an encoder without recurrence that summarizes the window in an order-independent way (a time mean or per-channel statistics), and we confirm this numerically.
```

## 17. §3.6, training-shuffle paragraph (1x model)

Problem: "all other windows" does not say which windows.

FIND:
```latex
all other windows in their original order;
```

REPLACE WITH:
```latex
validation and test windows in their original order;
```

## 18. §3.6, canonical training-shuffle paragraph

Problem: "in point estimate" dangles and the two percentages are not matched to probes.

FIND:
```latex
Shuffled training removes 69\% and 77\% of the canonical model's small gain in point estimate, but because
```

REPLACE WITH:
```latex
In point estimates, shuffled training removes 69\% (random forest) and 77\% (linear) of the canonical model's small gain, but because
```

## 19. §3.8 Comparison with Non-RBM Baselines

Problem: "probes for the reach quantities" is vague; the significant difference is on the reach-trend probe.

FIND:
```latex
The baselines are better on the probes for the reach quantities \RA{(0.66}
```

REPLACE WITH:
```latex
The baselines are better on the reach-trend probe \RA{(0.66}
```

## 20. §3.9, first sentence

Problem: Table 5 shows every encoder, not only the two RTRBMs.

FIND:
```latex
Table~\ref{tab:gait} gives the held-out-subject accuracies of the two \RB{probes for the canonical RTRBM and the secondary $1\times$ model.}
```

REPLACE WITH:
```latex
Table~\ref{tab:gait} gives the accuracy of both probes on held-out subjects for every encoder, \RB{including the canonical RTRBM and the secondary $1\times$ model.}
```

## 21. §3.9, Learned variance versus recurrence

Problem: "without it" could refer to the recurrent model.

FIND:
```latex
and without it the advantage over window PCA vanishes
```

REPLACE WITH:
```latex
and with fixed variance the advantage over window PCA vanishes
```

## 22. §3.10 Overlap paragraph

Problem: "both are" leaves the reader to fill in what they are.

FIND:
```latex
of the 2 seed-42 validation subjects of cohort~2, both are (0.4 per split).
```

REPLACE WITH:
```latex
of the 2 seed-42 validation subjects of cohort~2, both are test subjects in at least one reported split (0.4 per split).
```

## 23. §3.10, third bullet

Problem: "against 0.0013" reads as a comparison of two groups.

FIND:
```latex
Holm $p=0.055$, against $0.0013$ without re-selection)
```

REPLACE WITH:
```latex
Holm $p=0.055$, compared with $0.0013$ without re-selection)
```

## 24. §3.10, fourth bullet

Problem: same as above.

FIND:
```latex
Holm $p=0.07$), against $-0.001$ and $+0.004$ without re-selection;
```

REPLACE WITH:
```latex
Holm $p=0.07$), compared with $-0.001$ and $+0.004$ without re-selection;
```

## 25. §3.10, after the bullets

Problem: "is within it" is unclear.

FIND:
```latex
which gives a scale for the tuning noise; the cohort-2 recurrence comparison is within it.}
```

REPLACE WITH:
```latex
which gives a scale for the tuning noise; the cohort-2 recurrence difference is smaller than this.}
```

## 26. §4 Discussion, third paragraph

Problem: "Instead," has nothing to contrast with.

FIND:
```latex
Instead, variable-target reaching or task-directed policies would give the encoder more to differentiate and likely, as a result, produce richer cluster structure.
```

REPLACE WITH:
```latex
Variable-target reaching or task-directed policies would give the encoder more to tell apart and would likely produce richer cluster structure.
```

## 27. §5 Conclusion

Problem: "carry a reading in terms of" is unclear.

FIND:
```latex
whose $k$-means clusters carry a reading in terms of distance to the target and closing rate and transfer
```

REPLACE WITH:
```latex
whose $k$-means clusters group windows by distance to the target and closing rate and transfer
```
