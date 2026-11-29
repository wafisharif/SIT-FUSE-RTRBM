# Fixes for your coloured copy (Post_Review_Version___Copy_(1))

Each FIND occurs exactly once in your current main.tex. With all eight applied, the paper compiles with no errors, warnings or overfull boxes.

## 1. [MUST FIX] Abstract: restores the cohort qualification (cohort 2 beats only three of four baselines)

FIND:
```latex
\RA{give higher random-forest accuracy than} PCA and autoencoder baselines. \RC{However, freezing the learned variance shrinks this advantage for both cohorts.}
```

REPLACE WITH:
```latex
\RA{give higher random-forest accuracy than} PCA and autoencoder baselines \RA{in a cohort of 57 subjects, and than three of the four baselines in a cohort of 14 subjects.} \RC{However, freezing the learned variance shrinks this advantage for both cohorts.}
```

## 2. [MUST FIX] Section 3.1: missing opening parenthesis

FIND:
```latex
Aggregate MSE is not comparable across these we compute the Bernoulli model's MSE
```

REPLACE WITH:
```latex
Aggregate MSE is not comparable across these (we compute the Bernoulli model's MSE
```

## 3. [MUST FIX] Section 2.9: the list now reads as three probes

FIND:
```latex
We fit two probes, logistic regression, and a random forest (40 \RA{trees),
```

REPLACE WITH:
```latex
We fit two probes, a logistic regression and a random forest (40 \RA{trees),
```

## 4. [RECOMMENDED] Section 2.4: 'the multiplier used labels' is inaccurate wording; the choice did

FIND:
```latex
however, this secondary multiplier used some labels of subjects who also appear in the reported test sets.}
```

REPLACE WITH:
```latex
however, this choice used labels of subjects who also appear in the reported test sets.}
```

## 5. [RECOMMENDED] Introduction, first paragraph: dangling 'it'

FIND:
```latex
Therefore, when each observation is treated as an independent sample, it takes away that structure and reduces a movement to simply a set of disconnected snapshots.
```

REPLACE WITH:
```latex
Therefore, treating each observation as an independent sample takes away that structure and reduces a movement to simply a set of disconnected snapshots.
```

## 6. [RECOMMENDED] Introduction: 'by themselves' is ambiguous

FIND:
```latex
Standard RBMs process each input frame by themselves.
```

REPLACE WITH:
```latex
Standard RBMs process each input frame independently.
```

## 7. [COLOUR] Section 2.8: re-colours the pointer to the new gradient appendix (xLgA request)

FIND:
```latex
We checked the training gradients against exact maximum likelihood on models small enough to enumerate (Appendix~\ref{app:verify}). Including the path through the recurrent \RC{chain,
```

REPLACE WITH:
```latex
We checked the training gradients against exact maximum likelihood on \RC{models small enough to enumerate (Appendix~\ref{app:verify}). Including the path through the recurrent chain,
```

## 8. [COLOUR] Section 2.9: re-colours the cohort-2 sampling rate (ZNAr request)

FIND:
```latex
inverse kinematics at 60\,Hz;
```

REPLACE WITH:
```latex
inverse \RB{kinematics at 60\,Hz;}
```

## Optional: clearer revision note (in revcolors.tex)

FIND:
```latex
Text added or changed since the original submission is colored based on the reviewer's feedback it was added or changed in response to. \RA{Blue = Reviewer W18h}; \RB{orange = Reviewer ZNAr}; \RC{purple = Reviewer xLgA}.
```

REPLACE WITH:
```latex
Text added or changed in response to the reviewers is colored by reviewer: \RA{blue, Reviewer W18h}; \RB{orange, Reviewer ZNAr}; \RC{purple, Reviewer xLgA}.
```
