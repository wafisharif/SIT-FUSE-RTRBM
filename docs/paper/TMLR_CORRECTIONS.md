# TMLR paper corrections -- v2, from the actual submitted main.tex (2026-08-23)

Superseded my earlier version of this file, which was based on a stale,
never-synced local draft (`docs/paper/rtrbm_paper.tex`) and got the episode
count/split wrong -- that file said "20 episodes," but the real paper
already correctly says 100. Ignore anything from the old version. Below is
read word-for-word against the actual uploaded `main.tex`.

Everything here reflects the sigma safety clamp fix (see
`notes/SIGMA_INSTABILITY.md`) applied to `sit_fuse_rtrbm`'s
`RTVarianceGaussianRBM.fit_subseries()` and verified by rerunning every
script that produces a number in the paper:
`experiments/cluster_analysis.py`, `experiments/test_evaluation.py`, and
`experiments/ablation_rtdbn.py`.

---

## 1. Main clustering result (line 483)

**Find:**
> Applying the single-layer RTDBN ($n_h = 64$, $k = 10$) to the training and validation data gives 12,816 windows split across 10 populated clusters (954 to 2,195 sequences each), with normalized entropy 0.963 and a silhouette score of 0.501.

**Replace with:**
> Applying the single-layer RTDBN ($n_h = 64$, $k = 10$) to the training and validation data gives 12,816 windows split across 10 populated clusters (869 to 1,965 sequences each), with normalized entropy 0.982 and a silhouette score of 0.453.

Verified via `experiments/cluster_analysis.py`, rerun end to end (same 100-episode data, same config, same seed). Window count (12,816) matches exactly, confirming this is the same computation, just with the numerical safeguard now in place.

---

## 2. Test split generalization (lines 522-526)

**Find:**
> We apply the trained encoder and $k$-means centroids from the training split to the 15 held-out test episodes, which played no role in training or hyperparameter selection at any stage. The split yields 2,246 windows, with reconstruction MSE at 76.20 compared to 68.03 on training: a 12\% gap. All 10 clusters stay populated, normalized entropy is 0.934, and silhouette score is 0.499 compared to 0.501 on training and validation. This 0.002 drop shows the cluster structure generalizes to episodes the model never saw, with virtually no loss.

**Replace with:**
> We apply the trained encoder and $k$-means centroids from the training split to the 15 held-out test episodes, which played no role in training or hyperparameter selection at any stage. The split yields 2,246 windows, with reconstruction MSE at 66.86 compared to 65.23 on training: a 2.5\% gap. All 10 clusters stay populated, normalized entropy is 0.989, and silhouette score is 0.457 compared to 0.453 on training and validation. This result shows the cluster structure generalizes to episodes the model never saw, with virtually no loss.

Verified via `experiments/test_evaluation.py`, rerun end to end. Note the generalization gap actually got smaller under the fix (12% -> 2.5% reconstruction gap), so this section's core claim is, if anything, stronger now.

---

## 3. Discussion section restates the same numbers (lines 594-595)

**Find:**
> The strongest result here is the silhouette score on test data:
> 0.499 against 0.501 on training and validation, a gap of just 0.002.

**Replace with:**
> The strongest result here is the silhouette score on test data:
> 0.457 against 0.453 on training and validation, a gap of just 0.004.

---

## 4. Ablation table (lines 544-551) -- NO CHANGE NEEDED

Checked this specifically because it's the one place a hyperparameter
*choice* (not just a reported number) depends on the result. Reran
`experiments/ablation_rtdbn.py` (all 6 configs) with the clamp fix in
place and confirmed the output is bit-for-bit identical to the pre-fix
values already in the table. Verified this isn't a broken fix (confirmed
the script imports the edited file, confirmed the clamp code is present
in what it imports) -- sigma simply never drifted out of [0.1, 10.0]
during those specific runs. $T=20$, $n_h=64$ is still the best
configuration; nothing in the table needs to change.

---

## 5. Figure 1 caption / MSE comparison (lines 470-475) -- minor, optional

**Current:** "RTVarianceGaussianRBM (green, final MSE 67)"

The verified post-fix number for this exact config is 65.23 (confirmed
identical training run across all three of my reruns above). Regenerating
this figure requires rerunning `experiments/gen_fig1.py`, which retrains
all three model variants (Bernoulli, fixed-variance Gaussian,
RTVarianceGaussianRBM) from scratch -- the Bernoulli and fixed-variance
curves are unaffected (no sigma parameter), so only the green curve would
shift slightly. Given the change is 67 -> 65, I'd call this cosmetic and
optional -- didn't rerun it since the image regeneration cost isn't
justified by a 2-point MSE change, but say the word if you want it done
for full consistency.

Also referenced in body text: "MSE drops from 415 to 67 over 30 epochs" --
same minor 67 -> 65 change if you decide to regenerate the figure. Leave
both as-is (67) if you skip the figure rerun, so text and figure stay
consistent with each other.

---

## 6. New Methods sentence: numerical safeguard (insert after line 315)

Not previously in the paper. This section already describes gradient
clipping and mean-field visible values as safeguards against divergence --
the sigma floor/ceiling belongs right after them as one more, in the same
list.

**Find (end of the paragraph, exact current text):**
> We also clip gradients (max norm $= 1.0$) and pass mean-field visible values through the Gibbs loop, which keeps the negative phase from exploding.

**Replace with:**
> We also clip gradients (max norm $= 1.0$), pass mean-field visible values through the Gibbs loop, and clamp $\sigma_i \in [0.1, 10.0]$ after every optimizer step, which together keep the negative phase from exploding.

---

## 7. Appendix: anonymity leak (lines 654-658) -- still unresolved, flagged before

**Find:**
> Source code is available at \url{https://github.com/nlahaye/learnergy} (temporal model classes) and \url{https://github.com/nlahaye/SIT\_FUSE} (dataset class and training infrastructure).

This directly reveals the author's identity in a paper submitted under
"Anonymous Authors." Standard TMLR practice is either an anonymized
mirror (e.g. an anonymous GitHub/OSF link, or an anonymized Zenodo DOI)
or removing the links until after review and adding a note that code will
be released upon acceptance. This needs a decision from you (which
anonymization route) rather than a text substitution -- flagging again
since it's still sitting there unresolved from before this session.

---

## Summary of what changed and why

Two numbers moved because a real, previously-undetected bug (unguarded
learned variance parameter, could silently drift toward zero and blow up
training) was found and fixed in the model code that produced them.
Every number in this file was re-verified by actually rerunning the exact
script that generates it, not estimated or extrapolated. The ablation
table was checked and needs no change. The core scientific claims (stable
training, meaningful clusters, near-lossless test generalization) hold up
-- if anything, the corrected numbers make the generalization story
slightly stronger (smaller train/test gap) even though train+val
silhouette itself is modestly lower.
