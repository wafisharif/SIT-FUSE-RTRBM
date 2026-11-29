# Unnecessary count qualifiers ("two probes, ...", "three ..., namely ...")

Apply these after the 8 fixes in FIXES_colored_copy1.md (item 1 below assumes fix 3 there is already in). Each FIND occurs exactly once; with all of them applied the paper compiles with no errors or warnings.

Kept on purpose: "three specific contributions" (the reader needs to know how many follow) and "with two exceptions" in §2.10 (the count is the point of the sentence).

## 1. §2.9 Real Gait Data, last sentence of the second paragraph  (two probes)

FIND:
```latex
We fit two probes, a logistic regression and a random forest (40 \RA{trees), on the frozen embeddings
```

REPLACE WITH:
```latex
We fit a logistic regression and a random forest (40 \RA{trees) on the frozen embeddings
```

## 2. §2.8 Software, Library paragraph  (Learnergy classes, namely)

FIND:
```latex
We implement the temporal models as Learnergy classes, namely \texttt{RTRBM}
```

REPLACE WITH:
```latex
We implement the temporal models as the Learnergy classes \texttt{RTRBM}
```

## 3. §2.8 Software, Integration paragraph  (The stages are:)

FIND:
```latex
The stages are: encoder pretraining, the clustering stage, inference
```

REPLACE WITH:
```latex
The pipeline then runs encoder pretraining, clustering, inference
```

## 4. §2.10 Subject- and Episode-Level Uncertainty  (three families of contrasts, namely)

FIND:
```latex
We apply Holm correction within three families of contrasts, namely the four learned baselines per probe and cohort, the probes of the $\mathbf{W}'=0$ contrast (two for gait, three for reach), and the four cohort-by-probe cells for the summary statistics.
```

REPLACE WITH:
```latex
We apply Holm correction separately within the contrasts with the four learned baselines (per probe and cohort), the probes of the $\mathbf{W}'=0$ contrast (two for gait, three for reach), and the four cohort-by-probe contrasts with the summary statistics.
```

## 5. §3.1 Model Comparison, first sentence  (three visible-unit parameterizations, namely)

FIND:
```latex
\RA{with three visible-unit parameterizations, namely} Bernoulli units on min--max scaled data and fixed-variance and learned-variance Gaussian units on standardized data.
```

REPLACE WITH:
```latex
\RA{with} Bernoulli units on min--max scaled data and with fixed-variance and learned-variance Gaussian units on standardized data.
```

## 6. §3.8 Comparison with Non-RBM Baselines, first sentence  (plain non-probabilistic models ..., namely)

FIND:
```latex
We compare the RTRBM with plain non-probabilistic models on the same ten splits, scaling, windows, $k$-means, and probes, namely PCA on the flattened window or frame by frame,
```

REPLACE WITH:
```latex
On the same ten splits, scaling, windows, $k$-means and probes, we compare the RTRBM with PCA on the flattened window or frame by frame,
```

## 7. Figure 3 caption  (four observation-derived channels (columns):)

FIND:
```latex
across four observation-derived channels (columns): reach-error norm, joint-speed norm, muscle-activation norm, and tip displacement from the start of the window.
```

REPLACE WITH:
```latex
with columns showing the reach-error norm, joint-speed norm, muscle-activation norm, and tip displacement from the start of the window.
```

## 8. §1 Introduction, contributions paragraph  (Namely,)

FIND:
```latex
temporal RBMs. Namely, it turns
```

REPLACE WITH:
```latex
temporal RBMs. It turns
```
