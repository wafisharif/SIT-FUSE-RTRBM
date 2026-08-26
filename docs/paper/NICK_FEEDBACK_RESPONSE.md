# Response to Nick's feedback (2026-08-23)

Read against the actual current `main.tex` (from `TMLR__Paper_Submission__Copy_(2).zip`,
which already has the sigma-fix corrections applied). All 8 of Nick's
comments addressed below, plus 3 items found while auditing for the same
"expand every acronym" principle behind his MuJoCo comment, plus one
stale number caught along the way. Nothing removed, only reworded or added.

---

## 1. Unsupervised → self-supervised (Abstract)

Nick: both terms technically apply; self-supervised is what he uses in
recent manuscripts; your call. Researched the distinction: self-supervised
learning is a subset of unsupervised learning where the model generates
its own training signal from the data itself (pretext tasks, reconstruction
targets) rather than using external labels -- CD-trained RBMs fit this
description (the "negative phase" reconstruction acts as a self-generated
target). Going with self-supervised, matching Nick's stated current
convention. This exact phrase appears once, in the abstract.

**Find:**
> Most unsupervised methods treat each observation frame independently, discarding the temporal dependencies that separate a trajectory from a pile of unordered snapshots.

**Replace with:**
> Most self-supervised methods treat each observation frame independently, discarding the temporal dependencies that separate a trajectory from a pile of unordered snapshots.

(Left "unsupervised representation learning" and "unsupervised segmentation" elsewhere unchanged -- those describe the general field/SIT-FUSE's category correctly and weren't flagged.)

---

## 2. SME / hand-labeling paragraph flow

Nick: doesn't flow well. The SME-centrality sentence currently interrupts
the supervision→cost argument. Reordered so it acts as the reason
supervision looks attractive in the first place, immediately followed by
its cost -- same three ideas (supervision as typical fix, SME centrality,
hand-labeling cost/non-transfer), just connected differently.

**Find:**
> The typical fix has been supervision: train a classifier to predict movement phases, pathology scores, or task labels from annotated recordings \citep{altimemy2022deeplearningmovement}. Subject matter expertise should stay central to modeling, validation, and deployment in this space; clinicians and biomechanists are best positioned to judge whether a discovered pattern is meaningful. The problem is that exhaustively hand-labeling recordings against a predefined taxonomy demands a great deal of exactly that scarce expertise, and the resulting labels rarely transfer across populations, tasks, or measurement devices.

**Replace with:**
> The typical fix has been supervision: train a classifier to predict movement phases, pathology scores, or task labels from annotated recordings \citep{altimemy2022deeplearningmovement}. This approach keeps subject matter expertise appropriately central, since clinicians and biomechanists are best positioned to judge whether a discovered pattern is meaningful, but it demands a great deal of that same scarce expertise up front: exhaustively hand-labeling recordings against a predefined taxonomy is costly, and the resulting labels rarely transfer across populations, tasks, or measurement devices.

---

## 3 + 4. "Across many domains" overclaim + temporal/remote-sensing rework

These two comments land on the same paragraph, so one combined rewrite.

**Item 3** -- Nick: RBM/DBN hidden representations feeding downstream
clustering isn't a common general use case, mainly how he's applied it via
SIT-FUSE. Reframed as SIT-FUSE's specific approach, not a field-wide norm.

**Item 4** -- Nick (two comments): (a) temporal structure matters in remote
sensing too, so closing this gap is a multi-domain extension being tested
first on biomechanical data, not a biomechanics-only fix; (b) per-frame
analysis is valuable in its own right, and per-frame/per-timestep
representations can feed directly into a downstream time-aware system for
both spatial and spatiotemporal questions. Reworked so the paragraph
doesn't read as dismissing per-frame SIT-FUSE work.

**Find:**
> Restricted Boltzmann Machines (RBMs) are undirected energy-based models with a long track record in unsupervised representation learning \citep{hinton2006fast}. Their hidden representations feed downstream clustering across many domains, and stacking them into Deep Belief Networks (DBNs) trained layer by layer pulls out progressively more abstract features \citep{hinton2006fast}. SIT-FUSE \citep{lahaye2021sitfuse}, the pipeline this work extends, uses DBNs for unsupervised segmentation of remote sensing imagery. But every standard RBM processes each input frame on its own. Nothing conditions the hidden state at time $t$ on what the model saw at $t{-}1$, so no temporal context ever carries forward.

**Replace with (revised for tone -- see note below):**
> Restricted Boltzmann Machines (RBMs) are undirected energy-based models with a long track record in unsupervised representation learning \citep{hinton2006fast}, and stacking them into Deep Belief Networks (DBNs) trained layer by layer pulls out progressively more abstract features \citep{hinton2006fast}. Feeding those hidden representations into downstream clustering isn't the most common use of RBMs and DBNs in the wider literature, but it's the approach SIT-FUSE \citep{lahaye2021sitfuse}, the pipeline this work extends, takes for unsupervised segmentation of remote sensing imagery, and the approach we build on here.
>
> Temporal structure matters in remote sensing questions just as much as it does in biomechanics, so closing this gap is a multi-domain extension, and we're testing it on biomechanical data first as a controlled place to start. None of this argues against per-frame analysis, which is valuable on its own. Every standard RBM processes each input frame by itself. Nothing conditions the hidden state at time $t$ on what the model saw at $t{-}1$, so no temporal context carries forward within a single pass. But a per-frame representation is exactly what a downstream time-aware system needs as input, so the same pipeline can feed spatial questions directly, or spatiotemporal ones once it's paired with something recurrent.

(First draft of this was too stiff -- "rather than," "not the most common... but," heavy hedging. Rewritten to match the paper's own voice: short declaratives, plain "but"/"so" connectors, no throat-clearing. Split into two paragraphs since it's carrying two separate ideas -- SIT-FUSE's use of RBM/DBN clustering, then the temporal/per-frame argument -- and cramming both into one paragraph was part of why it read stiff.)

---

## 5. IIC collapse claim, Clustering subsection

Nick: "not necessarily the case, even though initial paper does this."
Researched IIC's frozen-encoder behavior: collapse under a frozen encoder
is not a general property of IIC -- it's context/data-scale dependent, and
practitioners (including Nick) successfully freeze encoders for IIC
regularly. Softened from a general claim to a specific observation, with
sample count flagged as the more likely explanation.

**Find:**
> We cluster the embeddings $\{\mathbf{e}_i\}$ with $k$-means ($k = 10$, 20 random restarts), instead of the Invariant Information Clustering (IIC) loss \citep{ji2019invariant} that SIT-FUSE's full pipeline normally uses. IIC needs the encoder and clustering head optimized jointly, and when the encoder is pretrained by Contrastive Divergence and then frozen, embeddings collapse to a single cluster under the IIC head, which we checked experimentally. $K$-means is the right baseline here, and it is also what SIT-FUSE used before adopting IIC.

**Replace with (revised for tone):**
> We cluster the embeddings $\{\mathbf{e}_i\}$ with $k$-means ($k = 10$, 20 random restarts), instead of the Invariant Information Clustering (IIC) loss \citep{ji2019invariant} that SIT-FUSE's full pipeline normally uses. IIC is usually trained with the encoder and clustering head optimized jointly. In our setup, when the encoder is pretrained by Contrastive Divergence and then frozen, embeddings collapse to a single cluster under the IIC head. That's probably not about freezing itself, more likely sample count at this data scale, but we haven't isolated it yet. $K$-means is the right baseline given what we saw, and it's also what SIT-FUSE used before adopting IIC.

---

## 6. MuJoCo acronym expansion, plus the same fix elsewhere

Nick: any abbreviation should be expanded on first use. Researched: MuJoCo
= "Multi-Joint dynamics with Contact" (Todorov et al.). Also audited the
rest of the paper for the same issue since Nick's comment is a general
principle, not MuJoCo-specific:

- **RBM** appears unexpanded in the Abstract ("the standard RBM") before
  its proper expansion in the Introduction body -- the abstract is
  technically the first use in the document.
- **BPTT** is parenthesized next to a description of backpropagating
  through the hidden-state chain, but "backpropagation through time" is
  never spelled out explicitly.
- **PCA** and **MSE** are never expanded anywhere in the paper. These are
  very standard, near-universal ML/stats abbreviations, so this is more
  of a judgment call than the others -- flagging both, your call whether
  TMLR wants that level of strictness applied to them too.

**Find (MuJoCo, Data section):**
> which uses MuJoCo \citep{todorov2012mujoco} to simulate a physiological upper-limb model on a fixed-target reaching task.

**Replace with:**
> which uses MuJoCo (Multi-Joint dynamics with Contact) \citep{todorov2012mujoco} to simulate a physiological upper-limb model on a fixed-target reaching task.

**Find (RBM, Abstract):**
> an extension of the standard RBM with a learned hidden-to-hidden recurrent connection

**Replace with:**
> an extension of the standard Restricted Boltzmann Machine (RBM) with a learned hidden-to-hidden recurrent connection

**Find (BPTT, Training Procedure):**
> After all $T$ steps, backpropagate through the accumulated cost, propagating gradients through the $\hat{\mathbf{h}}_{t-1}$ chain (BPTT).

**Replace with:**
> After all $T$ steps, backpropagate through the accumulated cost using backpropagation through time (BPTT), propagating gradients through the $\hat{\mathbf{h}}_{t-1}$ chain.

**Optional (PCA, first use in RTDBN Embeddings section):**
> PCA on the 64-dimensional embeddings puts 98.3\% of the variance on the first principal component

→
> Principal component analysis (PCA) on the 64-dimensional embeddings puts 98.3\% of the variance on the first principal component

**Optional (MSE, first use in Model Comparison section):**
> The Bernoulli model trains cleanly (MSE: $455 \to 401$)

→
> The Bernoulli model trains cleanly (mean squared error, MSE: $455 \to 401$)

---

## 7. Remove SFTemporalDataset class-name callout

Nick: describe how the data is handled, don't call out the class name
directly. Only one occurrence in the paper.

**Find:**
> \texttt{SFTemporalDataset} extends SIT-FUSE's data pipeline to handle multi-trial biomechanical recordings. A causal sliding window of length $T$ is applied within each episode before pooling, so no window crosses episode boundaries. The class accepts a pre-fitted sklearn scaler and drops windows containing fill values (the $-999999$ sentinel used throughout SIT-FUSE).

**Replace with:**
> We extend SIT-FUSE's data pipeline to handle multi-trial biomechanical recordings. A causal sliding window of length $T$ is applied within each episode before pooling, so no window crosses episode boundaries. The pipeline accepts a pre-fitted sklearn scaler and drops windows containing fill values (the $-999999$ sentinel used throughout SIT-FUSE).

(`\texttt{myoArmReachFixed-v0}` a few lines above this is a published
MyoSuite environment ID, not an internal class name -- left as is, that's
standard practice for citing a benchmark environment.)

---

## 8. IIC joint-training claim, Discussion section

Nick: not generally the case -- he typically freezes the encoder and
trains the decoder separately; more likely a function of sample count;
needs more experimentation. Same underlying issue as #5, different
location and different surrounding argument, so a separate rewrite rather
than a copy-paste.

**Find:**
> Choosing $k$-means over IIC was an intentional decision given how we trained the model. IIC needs the encoder and clustering head trained jointly, so the encoder learns features that are explicitly useful for clustering. When pre-training the encoder with Contrastive Divergence and then freezing it, embeddings collapse under the IIC head; we verified this experimentally. A natural next step is to explore joint training regimes that combine energy-based pretraining with an information-theoretic clustering objective, which would bring the pipeline closer to SIT-FUSE's full approach.

**Replace with (revised for tone):**
> Choosing $k$-means over IIC was an intentional decision given how we trained the model. IIC is commonly trained with the encoder and clustering head jointly, so the encoder learns features that are explicitly useful for clustering. That's not a strict requirement, though: frozen encoders trained separately from the clustering head can work well for IIC too. In our case, pre-training the encoder with Contrastive Divergence and freezing it caused embeddings to collapse under the IIC head, which we verified experimentally, but at our data scale we can't rule out sample count as the real explanation instead of freezing. A natural next step is exploring joint training regimes that combine energy-based pretraining with an information-theoretic clustering objective, and pinning down whether it's freezing or scale that's responsible -- which would also bring the pipeline closer to SIT-FUSE's full approach.

---

## Bonus: stale number caught during this pass (not from Nick)

The Discussion section already correctly says the test/train silhouette
gap is 0.004 (from the earlier sigma-fix correction), but the Conclusion
still says 0.002 -- a leftover from before that fix. Internal
inconsistency, same document.

**Find (Conclusion):**
> Test-split silhouette score matches training silhouette to within 0.002, and the embeddings sit on a low-dimensional manifold consistent with the sequential structure of the task.

**Replace with:**
> Test-split silhouette score matches training silhouette to within 0.004, and the embeddings sit on a low-dimensional manifold consistent with the sequential structure of the task.
