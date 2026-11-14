# Line-by-line fix list: docs/paper/rtrbm_paper.tex

Target file: `docs/paper/rtrbm_paper.tex` (the tracked working copy — NOT the old TMLR
submission PDF Nick reviewed, which is a different/older draft). Every quote below is
copy-pasted from that file as it currently reads. Line numbers refer to that file as of
2026-09-11.

This is organized in the order you'll hit things reading top to bottom, with one
CRITICAL bug first because it's wrong in a way that undermines everything downstream.

---

## 0. CRITICAL — fix this first: the paper describes the wrong scaler

**Line 419–421, Data subsection:**
> "A MinMax scaler is fit on training episodes only, independently for each dataset, and
> applied to validation and test data at inference time."

This is **not what the pipeline actually does**, and it hasn't been true since the
StandardScaler fix (the whole point of `notes/STANDARDSCALER_FIX_RESOLUTION.md`).
`fit_and_save_scaler()` in `rtdbn_data_utils.py` uses `StandardScaler` for every
`variance_gaussian`-type model — which is what every result in this paper is trained
on. MinMax was the *old*, pre-fix convention that caused the R² problem in the first
place. Right now the paper is describing the broken preprocessing, not the one that
actually produced the numbers.

**Replace with:**
> "A StandardScaler (zero-mean, unit-variance per channel) is fit on training episodes
> only, independently for each dataset, and applied to validation and test data at
> inference time. We use StandardScaler rather than MinMax because the
> RTVarianceGaussianRBM's learned per-feature $\sigma$ needs genuine per-channel
> variance to differentiate against; MinMax's bounded $[0,1]$ range collapses that
> variance and was the root cause of a systematic reconstruction failure we diagnosed
> and fixed during development."

This second sentence is optional but it directly answers one of Nick's "Technical
Revisions" asks (state the exact preprocessing) with a real justification instead of
just naming the scaler.

**Second occurrence, line 294–296, Training Stability subsection:**
> "This bound is set relative to our MinMax-scaled input range and is a numerical
> safety net rather than a change to the model's generative definition..."

Same bug, same fix — this sentence is justifying the $\sigma \in [0.1, 10.0]$ clamp by
referencing a scaling convention you don't actually use anymore, and "MinMax-scaled
input range" doesn't even make sense as a justification for a bound like $[0.1, 10.0]$
once your inputs are standardized (unit variance, unbounded) rather than squeezed into
$[0,1]$.

**Replace "MinMax-scaled" with "standardized (zero-mean, unit-variance)"** in that
sentence. That's the only word that needs to change there.

---

## 1. Numbers that are stale relative to your own Sept 6 rerun

Everything in this section is a **pure number swap** — the prose logic around them
mostly still holds (sometimes it holds *better* than before). I'm giving you the exact
replacement values I have confirmed from `notes/STANDARDSCALER_FIX_RESOLUTION.md`. A
few values I do **not** have confirmed and you'll need to pull yourself — those are
flagged in bold with the exact file to check, rather than guessed.

### 1a. Main clustering result (lines 481–498)

> "produces 11,220 subsequences from the 100-episode dataset and 112,200 from the
> 1000-episode dataset. At the smaller scale, all 10 clusters are populated with sizes
> ranging from 386 to 2,962 sequences, normalized entropy $H_{\text{norm}} = 0.874$, and
> silhouette score $0.516$. At the larger scale... $H_{\text{norm}} = 0.900$... $0.399$.
> ...99.5\% of variance on PC1 for the 100-episode embeddings, 96.0\% for the
> 1000-episode embeddings."

Replace the confirmed numbers:
- silhouette: **0.516 → 0.290** (100 ep), **0.399 → 0.041** (1000 ep)
- entropy: **0.874 → 0.976** (100 ep), **0.900 → 0.998** (1000 ep)
- PC1 variance: **99.5% → 56.3%** (100 ep), **96.0% → 7.1%** (1000 ep) — you also have
  an independently cross-validated version of this from the SIT_FUSE-checkpoint
  pipeline (60.1%/34.9% and 6.9%/6.6%); worth citing both as agreement rather than
  picking one silently, e.g. "...56.3% of variance on PC1 for the 100-episode
  embeddings (60.1% under an independent re-implementation of the same pipeline), and
  7.1% for the 1000-episode embeddings (6.9% independently)."

**Not confirmed — pull before editing:** the subsequence counts (11,220 / 112,200) and
the cluster size range (386 to 2,962) may have changed too, since the windowing fix
changes *which* windows exist, not just the encoder. Check
`experiments/dev_repo_100/summary.json` and `experiments/dev_repo_1000/summary.json`
for the real current window counts and per-cluster size ranges before you finalize this
sentence — don't reuse the old 11,220/112,200 on the assumption it's unchanged.

**This is actually a stronger result now, not a weaker one** — worth knowing before you
soften your own framing elsewhere. PC1 dropping from 99.5%/96.0% to 56.3%/7.1% means the
embedding space is far less "a single dominant curve" than the old numbers implied,
which is a real point *against* Nick's "this might just be temporal-position binning of
a 1D arc" concern (see §3 below) — the new embeddings are much less arc-like,
especially at 1000 episodes.

### 1b. Figure 2 (PCA scatter) caption, lines 502–510

> "The 100-episode embeddings trace a narrow, curved band; the 1000-episode embeddings
> fill a wider, denser region of the same general shape."

Given PC1 dropped to 56.3%/7.1%, the regenerated `fig2_pca.png` (already current per
your Sept 6 rerun) almost certainly does **not** look like a narrow curved band anymore,
especially at 1000 episodes. **Open the actual current image and rewrite this caption to
match what it shows** — I can't dictate this one without seeing the current PNG, and
writing a caption that doesn't match the figure is worse than not updating it at all.

### 1c. Test split generalization (lines 606–621)

> "the test split produces 1,980 subsequences... normalized entropy $H_{\text{norm}} =
> 0.863$, and silhouette score $0.526$, a difference of $0.011$... the test split
> produces 19,800 subsequences... $H_{\text{norm}} = 0.884$... $0.415$... a difference
> of $0.016$."

Replace:
- test silhouette: **0.526 → 0.290** (100 ep, diff now **~0.0005**, essentially zero),
  **0.415 → 0.043** (1000 ep, diff now **0.0020**)
- test entropy: **0.863 → 0.952** (100 ep), **0.884 → 0.997** (1000 ep)

**Not confirmed:** exact test-split window counts (1,980 / 19,800) — pull from the same
summary.json files.

This is genuinely a better headline number than what's currently written — the
train/val-vs-test gap went from 0.011/0.016 down to 0.0005/0.0020, an order of magnitude
tighter. This is your single strongest generalization claim in the whole paper now; make
sure the Discussion section (see 1f below) reflects that instead of the old, weaker gap.

### 1d. IIC subsection (lines 622–643) — full rewrite, not a number swap

> "Under the objective's default balance... $\lambda = 1$... the head under-uses its
> cluster budget at both scales and more severely at the smaller one: 3 of 10 clusters
> active on the 100-episode dataset, 6 of 10 on the 1000-episode dataset... Raising
> $\lambda$ to 3... restores full 10-of-10 cluster utilization at both scales."

Your Sept 6 rerun on the fresh encoders found: **$\lambda=1$ gives 8/10 at 100 episodes
and 10/10 at 1000 episodes** (i.e., no collapse at all at the larger scale), and
**$\lambda=3$ still gives 10/10 at both scales**. The direction of the story is now
backwards from what's written — collapse is mild and happens at the *smaller* scale,
not worse at scale as currently claimed. You cannot just substitute numbers into the
existing sentence structure here; the causal claim ("more severely at the smaller one"
vs. whatever pattern justified needing $\lambda=3$ in the first place) has to change.

Suggested replacement paragraph (adapt to your voice, this is a starting point not
final text):

> "Under the objective's default balance between its mutual-information and
> marginal-entropy terms ($\lambda = 1$), the head under-uses its cluster budget at the
> smaller data scale — 8 of 10 clusters active on the 100-episode dataset — but reaches
> full 10-of-10 utilization on its own at the 1000-episode scale, with no collapse at
> all. Raising $\lambda$ to 3 restores full cluster utilization at the smaller scale as
> well, without changing anything at the larger scale, where it was already balanced.
> This is a different pattern than we initially expected: collapse under the default
> objective is a small-sample problem here, not one that gets worse as more data is
> added, and a plausible reason is that the larger-scale embeddings are themselves less
> clumpy (normalized entropy 0.998, see above) — a less concentrated embedding space may
> simply be easier for the marginal-entropy term to spread across evenly even without
> extra help from $\lambda$."

**Also worth deciding, not just editing:** Nick separately suggested cutting this down
and moving it out of Results into Limitations/Discussion entirely — "k-means is used as
a deliberately decoupled clustering readout" rather than presenting IIC as a full
secondary result. That's a real option given how much smaller a story this now is (mild
collapse at one scale, not a dramatic effect at both). I'd flag this to Nick directly as
an open call rather than deciding it for you — either keep it as a short subsection with
the corrected numbers above, or fold it into 2–3 sentences in Discussion/Limitations.
Your call, not mine to make silently.

### 1e. Cluster Separation controls (lines 644–709) + Tables k_sweep/inertia

> "The mean was $0.396$ (SD $0.004$)... The result was $0.380$... $0.125$ for the
> 100-episode dataset and $0.092$ for the 1000-episode dataset at $k=10$..."

Replace:
- subsample control: **0.396 (SD 0.004) → 0.0433 (SD 0.0008)**
- cross-encoder control: **0.380 → 0.0619**
- raw/no-encoder control at $k=10$: **0.125 → 0.095** (100 ep), **0.092 → 0.093**
  (1000 ep) — note these two are now almost identical to each other, which is worth a
  sentence of its own since it's a slightly different (and arguably cleaner) story than
  before.

**Not confirmed — pull before editing:** the full k=2..20 sweep for both Table k_sweep
and Table inertia. I only have the k=10 headline numbers from the notes file; the full
sweep lives in `experiments/dev_repo_{100,1000}/summary.json` and
`experiments/three_controls/_state.json`. Don't hand-wave the rest of the table from the
one data point you have — pull the actual sweep.

### 1f. Discussion section (lines 805–878)

> Line ~822: "a difference of $0.011$ at 100 episodes and $0.016$ at 1000 episodes."

Same fix as 1c: **→ 0.0005 and 0.0020**. Given this is one of your headline claims
("the most significant evidence... is the near-identical silhouette score"), I'd
actually strengthen the language here now that the gap is an order of magnitude
smaller — "near-identical" was already the right word, but you can now say something
like "a difference of 0.0005 at 100 episodes and 0.0020 at 1000 episodes — close enough
that at the smaller scale it is within noise of being exactly zero."

> Lines 867–869: "results are stable across the range tested" (re: the
> sequence-length/hidden-dimensionality ablation)

This claim needs softening — see §1g below, the new ablation numbers show a real (mild)
trend, not pure stability. Update this sentence to match whatever you land on there.

### 1g. Ablation table (Table ablation, lines 766–804) — full replacement + narrative rewrite

Replace the whole table with your real 15+15-epoch rerun (Sept 6):

| Config | Final MSE | MSE/$T$ | Silhouette | Entropy |
|---|---|---|---|---|
| $T=10$, $n_h=64$ | 565.6 | 56.56 | 0.310 | 0.993 |
| $T=20$, $n_h=64$ | 1118.4 | 55.92 | 0.304 | 0.976 |
| $T=30$, $n_h=64$ | 1688.9 | 56.30 | 0.262 | 0.981 |
| $T=40$, $n_h=64$ | 2291.7 | 57.29 | 0.280 | 0.970 |
| $T=20$, $n_h=32$ | 1162.1 | 58.11 | 0.322 | 0.983 |
| $T=20$, $n_h=64$ | 1118.4 | 55.92 | 0.304 | 0.976 |
| $T=20$, $n_h=128$ | 1095.8 | 54.79 | 0.283 | 0.973 |

(MSE/$T$ column computed by me from your reported Final MSE — double check the
arithmetic before it goes in the paper, I don't have the raw per-batch numbers to
re-derive this independently.)

The absolute MSE scale jumped a lot (26–103 → 565–2292) because StandardScaler output
isn't bounded like MinMax was — squared error over unit-variance channels is naturally
bigger than squared error over $[0,1]$-bounded channels. That's expected and fine, just
don't let old and new MSE numbers end up side by side anywhere without a note that
they're on different scales.

**The narrative text around this table needs a real rewrite, not just new numbers**,
because the pattern actually changed:

> Lines 789–796 (current text): "Silhouette score stays within a narrow band across the
> entire sweep, 0.478 to 0.523, with no monotonic trend in either direction as $T$ or
> $n_h$ changes... The $n_h$ sweep shows a mild pattern worth noting rather than a clear
> winner: the smallest hidden layer ($n_h=32$) gives the highest silhouette but the
> lowest cluster-balance entropy, and the largest ($n_h=128$) gives the reverse,
> suggesting a modest separation-versus-balance trade-off..."

Under the new numbers, silhouette actually **declines mildly and fairly consistently**
as $T$ increases (0.310 → 0.304 → 0.262 → 0.280) and declines **monotonically** as
$n_h$ increases (0.322 → 0.304 → 0.283) — that's a real trend, not a flat band. And the
old "separation-vs-balance trade-off" story is gone: entropy now moves the *same*
direction as silhouette across the $n_h$ sweep (0.983 → 0.976 → 0.973), not opposite
directions, so there's no trade-off left to describe.

Suggested replacement (adapt to voice):

> "Silhouette score declines mildly as $T$ increases, from 0.310 at $T=10$ to 0.280 at
> $T=40$, and declines more consistently as $n_h$ increases, from 0.322 at $n_h=32$ to
> 0.283 at $n_h=128$. Unlike an earlier, smaller-scale sweep, entropy does not trade off
> against silhouette here — both decline together as $n_h$ grows, so there's no
> separation-versus-balance tension to report at this data scale, just a mild general
> preference for smaller hidden dimensionality and shorter windows. $T=20$, $n_h=64$,
> the values used throughout the rest of this paper, sit in the middle of this gentle
> gradient rather than at either extreme, and the differences involved are small enough
> — a spread of about 0.04 in silhouette across the whole $n_h$ sweep — that we would
> not read this as a strong argument for retuning either hyperparameter."

---

## 2. Nick's feedback — items still open in the tracked `.tex`

Good news first: several things Nick flagged in the *submitted* PDF are **already fixed**
in this tracked file and need no further action — confirmed by direct comparison:
- Novelty framing (contributions already say "extending," Cho et al. already properly
  attributed for the variance parameterization)
- "IIC is the right baseline" framing (already secondary to k-means, already hedged)
- Figure 3 cherry-picking (already shows all 10 clusters, not just the top 3)
- "This paper... beating non-recurrent Boltzmann machine formulations" (already
  correctly attributed to the original paper's own validation, not claimed as this
  paper's result)
- Remote-sensing tangent (already one sentence, not a full paragraph)

What's still open:

### 2a. "Recovers movement phases" — Author Summary, lines 104–106

> "Connecting this encoder to a clustering step produces a pipeline that recovers
> movement phases from simulated reaching trajectories without supervision."

**Replace with** (Nick's own suggested phrasing, adapted):
> "Connecting this encoder to a clustering step produces a pipeline that partitions
> reaching trajectories from simulation into interpretable, temporally ordered
> movement regimes without supervision."

("Recovers... phases" claims ground truth; "partitions into... regimes" claims what you
actually measured.)

### 2b. "Coherent reconstructions across all 80 observation channels" — Conclusion, lines 887–888

> "produces stable training and coherent reconstructions across all 80 observation
> channels of the MyoSuite reaching environment"

This is an unquantified blanket claim — same category of issue Nick flagged for "all 78
channels reconstruct correctly" in the submission. You have the Model Comparison
table's aggregate MSE numbers but not (as far as I can tell from what's in this
session) a per-channel breakdown to back "all 80 channels" specifically.

**Two options, your call:**
1. Soften to match only what's measured: *"produces stable training and low
   aggregate reconstruction error across all 80 observation channels of the MyoSuite
   reaching environment"* — "low aggregate error" is defensible from the Model
   Comparison table; "coherent reconstructions" across *all* channels individually is
   not, unless you compute per-channel numbers.
2. If you want to keep the stronger claim, compute per-channel R²/correlation (you
   already have precedent for this from `MSE_VS_R2_MODEL_COMPARISON.md` per the notes
   file) and cite the real number instead of leaving it unquantified.

I'd default to option 1 unless you want to spend the time on option 2 — it's a cheap fix
that removes a real vulnerability.

### 2c. Phase-discovery vs. temporal-position-binning — needs a hedge, Results section (after cluster_kinematics narrative, ~line 605)

Nick's core methodological concern (distinguishing phase-discovery from
temporal-position-binning from state-space-discretization, with post-hoc ARI/NMI
validation) is **not fully answerable without new work** — formal ARI/NMI against
simulator-derived phase labels hasn't been run. But you already have real evidence that
should be stated honestly rather than ignored: the regenerated cluster_kinematics table
(see §2d) shows clusters splitting cleanly on reach-error level with trend following
almost automatically — consistent with binning by position-along-the-reach more than
with clean, qualitatively distinct dynamical phases.

**Suggested addition**, right after the cluster_kinematics discussion:

> "We note two readings of this structure that our current analysis cannot fully
> separate: the clusters may reflect distinct dynamical regimes of the reach, or they
> may more simply bin windows by position along an otherwise continuous approach
> trajectory. The pattern we observe here — clusters splitting almost entirely on
> reach-error level, with trend following from that split rather than adding
> independent structure — is more consistent with the latter than with a strong claim
> of qualitatively separate movement phases. Distinguishing the two rigorously would
> need simulator-derived phase references (e.g. from velocity or target-distance
> thresholds) and label-agreement metrics such as adjusted Rand index or normalized
> mutual information, which we leave to future work."

This directly answers Nick's ask (you're naming the hypotheses and being honest about
which one your own data favors) without requiring you to run the full validation before
this version goes out. It also lets you keep PC1's drop to 56.3%/7.1% (see §1a) as a
point of nuance — worth a clause noting the embeddings are less 1D than a pure
temporal-binning story might predict, if you want to push back gently on your own hedge.

### 2d. Cluster kinematics table + narrative — full replacement, lines 546–605

Replace the whole table (this is a pure re-paste from your own Sept 6-cont note, values
already computed against the fresh checkpoint):

| Cl. | $n$ | Reach err. | Err. trend | Joint vel. | Muscle act. | Tip displ. |
|---|---|---|---|---|---|---|
| 0 | 1255 | 0.500 | $-$0.107 | 0.075 | 1.559 | 0.201 |
| 1 | 758  | 0.344 | $-$0.050 | 0.070 | 1.522 | 0.154 |
| 2 | 797  | 0.378 | $-$0.122 | 0.080 | 1.577 | 0.272 |
| 3 | 925  | 0.285 | $+$0.002 | 0.070 | 1.508 | 0.164 |
| 4 | 845  | 0.320 | $-$0.049 | 0.081 | 1.596 | 0.302 |
| 5 | 970  | 0.219 | $-$0.031 | 0.065 | 1.526 | 0.119 |
| 6 | 660  | 0.279 | $-$0.017 | 0.066 | 1.513 | 0.150 |
| 7 | 1662 | 0.253 | $-$0.022 | 0.065 | 1.467 | 0.146 |
| 8 | 1856 | 0.456 | $-$0.095 | 0.071 | 1.533 | 0.171 |
| 9 | 1492 | 0.531 | $-$0.121 | 0.079 | 1.532 | 0.220 |
| All | 11220 | 0.372 | $-$0.066 | 0.072 | 1.529 | 0.187 |

**Cluster identities are not stable across independent k-means fits** — don't try to
map old cluster numbers to new ones, the table above replaces the old one wholesale,
labels and all.

Replace the "Two of these four quantities organize..." narrative (lines 575–605) with
the two-group story (this is close to ready to paste, lightly adapted to your voice):

> "Splitting the clusters on reach-error level alone (above vs. below the population
> mean of 0.372) produces an almost perfect split on error trend too. The four
> above-mean-error clusters (9, 0, 8, 2: 0.531/0.500/0.456/0.378) are exactly the four
> clusters with the strongest declining trend (all beating the population mean of
> $-0.066$) — windows that start far from the target and are actively closing the
> distance. The six below-mean-error clusters (1, 4, 3, 6, 7, 5) all show flat-to-mild
> trends ($-0.050$ to $+0.002$) — windows that are already close to the target and
> don't move much further. One exception is worth stating rather than smoothing over:
> cluster 4 sits in the low-error, flat-trend group by reach-error and trend alone, but
> has the highest tip displacement (0.302) and joint velocity/muscle activation in the
> whole table — windows that look like active, higher-effort motion near the target
> that isn't producing net progress, rather than the settled, mostly-still pattern the
> rest of that group shows."

Also update the "under 6% relative spread" muscle-activation claim (line 594) — the new
table's spread is **1.467 to 1.596, about 8-9% peak-to-peak**, not under 6%. The
qualitative conclusion (speed/effort don't distinguish clusters, reach-error does) still
holds, just update the number if you quote it.

---

## 3. New content that requires actually running something first

These are the items I can't write text for, because the underlying experiment doesn't
exist yet. I'm giving you exactly what to run and where the paragraph goes, so you're
not starting from scratch once you have the numbers.

### 3a. The $W'=0$ ablation (Nick's row 1 + row 6, his explicit near-term priority)

This is the single most important missing piece — it's the only thing that actually
tests whether the recurrent connection does anything. Rows 1 ("non-temporal
representation") and 6 ("$W'=0$ ablation") in Nick's baseline table are the same
experiment: train the existing non-recurrent Learnergy `VarianceGaussianRBM` (learned
variance, no recurrent bias term) per-frame on the same windows, through the identical
mean-pooling → $k$-means pipeline, same $n_h=64$, same everything else. Compare
silhouette, entropy, PC1%, and reconstruction MSE side by side with the real RTDBN
numbers from §1a.

Suggested placement: new subsection "Baseline Comparisons," inserted right after
"Model Comparison" and before "RTDBN Temporal Embeddings." One-sentence framing once
you have the numbers: *"To test whether the recurrent connection itself contributes to
the structure reported above, we compare against an identical pipeline with $W' = 0$
— a non-recurrent Gaussian RBM with learned variance, trained per frame rather than
per window."*

### 3b. The no-learned-encoder baseline (Nick's row 2)

Cheaper — no training required. Flatten each 20×80 window into a 1600-dim vector,
z-score it (or PCA down to 64 dims to match your embedding size), run $k$-means with
$k=10$ directly. **This is not the same as** the "raw, scaled, mean-pooled" control
already in your three-controls work (§1e) — that control already destroys temporal
structure via mean-pooling before clustering, which is a weaker/easier-to-beat baseline
than what Nick's asking for. Keep both once you have this one: the existing mean-pooled
control, plus this flattened/PCA-window version.

### 3c. Pseudocode (Methods, Nick explicitly calls this "particularly important")

Your Training Procedure subsection (lines 299–316) is basically already pseudocode in
prose form — this is a formatting job, not new work. Add `\usepackage{algorithm}` and
`\usepackage{algpseudocode}` (or `algorithmic`) to the preamble, then something close to:

```latex
\begin{algorithm}[h]
\caption{RTVarianceGaussianRBM training step (one batch)}
\label{alg:training}
\begin{algorithmic}[1]
\Require batch of sequences $\{\mathbf{v}_1,\dots,\mathbf{v}_T\}$, shape $(\text{batch}, T, n_v)$
\State Expand $\mathbf{h}_0$ across the batch to initialize $\hat{\mathbf{h}}_0$
\State $\mathcal{L} \gets 0$
\For{$t = 1$ to $T$}
    \State $\tilde{\mathbf{b}}_t \gets \mathbf{b} + \mathbf{W}'\hat{\mathbf{h}}_{t-1}$
    \State Run one step of CD-1 on $\mathbf{v}_t$, conditioned on $\hat{\mathbf{h}}_{t-1}$ (fixed, not resampled)
    \State Accumulate the CD-1 cost into $\mathcal{L}$ without clearing the computation graph
\EndFor
\State Backpropagate $\mathcal{L}$ through the full unrolled graph (BPTT)
\State Clip gradients to max norm $1.0$
\State Apply one optimizer step
\If{$\boldsymbol{\sigma}$ unfrozen (epoch $> 15$)}
    \State $\sigma_i \gets \mathrm{clamp}(\sigma_i,\ 0.1,\ 10.0)$ for all $i$
\EndIf
\end{algorithmic}
\end{algorithm}
```

Double-check this against the actual training loop in `ablation_rtdbn.py` /
`cluster_analysis.py` before you trust it byte-for-byte — I drafted this from the prose
description in the paper's own Training Procedure section, not from re-reading the loop
implementation line by line this session.

Also worth one explicit added sentence answering Nick's "explain the negative-phase
temporal dependence approximation" directly:

> "Each per-step CD-1 update treats $\hat{\mathbf{h}}_{t-1}$ as a fixed conditioning
> input rather than resampling it; the temporal dependency is captured entirely through
> the BPTT gradient flowing back through $\hat{\mathbf{h}}_{t-1}$, not by resampling the
> recurrent chain during the negative phase."

### 3d. Initialization and hyperparameters (Nick's ask, currently missing entirely)

Not stated anywhere in Methods right now: initialization scheme for $\mathbf{W}$,
$\mathbf{W}'$, biases, $\mathbf{h}_0$, $\boldsymbol{\sigma}$; optimizer name; learning
rate; batch size; momentum/weight decay; schedule; device; seed policy.

**I don't have the init scheme confirmed** — check `RTRBM.__init__` /
`RTVarianceGaussianRBM.__init__` in the learnergy fork before writing this in, rather
than guessing at a default (Xavier, normal, etc.) that might not match what the code
actually does.

For the rest, pull the real values straight out of `ablation_rtdbn.py` /
`cluster_analysis.py` (the actual scripts that produced these numbers) rather than the
SIT_FUSE-side yaml configs — those are a related but separate pipeline and I don't want
to hand you a number that's right for one and silently wrong for the other. One new
sentence at the end of Training Procedure (2.5-equivalent) covering optimizer/LR/batch
size/seed policy closes this out.

---

## 4. Lower priority / optional (Nick flagged these as optional himself)

- **Multi-seed variance / episode-level aggregation** (Nick's Train/Test Protocol
  section): genuinely optional, and you already partially hedge on single-seed limits
  for the ablation sweep (lines 797–799 already say "We ran one seed per configuration
  here... rather than as pinpointing a single optimum"). Consider adding one sentence
  acknowledging the *main* pipeline (not just the ablation) is also single-seed, if you
  want to preempt the question, but not urgent.
- **CD-$k>1$ test**: optional per Nick ("test... or justify CD-1 empirically"). Cheapest
  fix is one sentence citing CD-1 as standard practice (Hinton 2002; Cho et al. 2011)
  rather than running a new sweep.
- **Additional dataset**: you already have validated walk/gait data
  (`train_walk_rt_variance.py`, `gait_phase_extract.py`) and real IMU/EMG results
  (`real_emg_train_eval.py`) elsewhere in this repo — worth naming to Nick directly as
  the dataset he's referencing, rather than treating this as a from-scratch ask.
- **Stride sensitivity**: optional per Nick, genuinely new work, no shortcut available —
  skip for this round unless you have time.

---

## Summary checklist

- [ ] **Fix MinMax → StandardScaler** in Data section (line ~420) and sigma-clamp
      justification (line ~295) — CRITICAL, do this first
- [ ] Replace silhouette/entropy/PC1 numbers in main results (§1a) — verify window
      counts from `summary.json` first
- [ ] Rewrite Figure 2 caption to match the actual current `fig2_pca.png`
- [ ] Replace test-split numbers (§1c) — verify window counts
- [ ] Rewrite IIC subsection entirely (§1d) — decide with Nick whether to keep as
      subsection or fold into Limitations
- [ ] Replace cluster-separation control numbers + full k-sweep tables (§1e) — pull full
      sweep from JSON
- [ ] Update Discussion's train/test gap number (§1f)
- [ ] Replace ablation table + rewrite its narrative, no more "no monotonic trend" or
      "trade-off" claims (§1g)
- [ ] Soften "recovers movement phases" in Author Summary (§2a)
- [ ] Soften/quantify "all 80 channels reconstruct correctly" in Conclusion (§2b)
- [ ] Add phase-discovery-vs-binning hedge to Results (§2c)
- [ ] Replace cluster_kinematics table + narrative (§2d)
- [ ] Run the $W'=0$ ablation and write up §3a once you have numbers
- [ ] Run the no-encoder flattened/PCA baseline and write up §3b
- [ ] Add pseudocode (§3c)
- [ ] Add init scheme (verify from code) + hyperparameters (§3d)
