# Colour-coding replacements for main.tex (version 15)

## How to use

1. In Overleaf, create a new file named `revcolors.tex` in the same folder as `main.tex` and paste the content of the attached `revcolors.tex` into it. All colours, the colour macros and the revision note live in that one file.
2. Apply the replacements below, in any order. Each FIND block occurs exactly once in your current `main.tex`. Use Overleaf's search (Ctrl+F) with a distinctive phrase from the FIND block to jump to it, select the block, and paste the REPLACE block over it.
3. Coloured text is wrapped as `\RA{...}` (blue, first round, W18h), `\RB{...}` (orange, second round, ZNAr) or `\RC{...}` (purple, third round, xLgA). Changed equations use `\color{revC}` on their first line.
4. To change a colour later, edit its RGB values in `revcolors.tex`. To print everything in black for the final version, set the three colours to `{RGB}{0,0,0}` and replace the `\revisionnote` definition with `\newcommand{\revisionnote}{}`.

Faster alternative: replace the whole of `main.tex` with the attached `main_colored.tex` (identical to applying every block below) and add `revcolors.tex`.

Checked: applying all 78 blocks to version 15 reproduces the coloured file exactly; it compiles with no errors, undefined references or overfull boxes, and all 24 pages are pixel-identical to the coloured PDF sent earlier.

## Contents

- [Preamble](#preamble) (1 block, from #1)
- [Abstract](#abstract) (1 block, from #2)
- [Introduction](#introduction) (8 blocks, from #3)
- [Restricted Boltzmann Machines](#restricted-boltzmann-machines) (1 block, from #11)
- [Training RTVarianceGaussianRBM](#training-rtvariancegaussianrbm) (3 blocks, from #12)
- [Recurrent Temporal Deep Belief Network](#recurrent-temporal-deep-belief-network) (2 blocks, from #15)
- [Clustering](#clustering) (2 blocks, from #17)
- [Data](#data) (4 blocks, from #19)
- [Software Implementation, Verification and Integration with SIT-FUSE](#software-implementation-verification-and-integration-with-sit-fuse) (2 blocks, from #23)
- [Real Gait Data and Probe Protocol](#real-gait-data-and-probe-protocol) (3 blocks, from #25)
- [Subject- and Episode-Level Uncertainty](#subject-and-episode-level-uncertainty) (1 block, from #28)
- [Model Comparison](#model-comparison) (2 blocks, from #29)
- [RTDBN Embeddings and Movement Clustering](#rtdbn-embeddings-and-movement-clustering) (4 blocks, from #31)
- [Test Split Generalization](#test-split-generalization) (1 block, from #35)
- [Determining if Recurrence Matters: A W'= 0 Ablation](#determining-if-recurrence-matters-a-w-0-ablation) (2 blocks, from #36)
- [Does the Result Depend on the Learning Rate of W'?](#does-the-result-depend-on-the-learning-rate-of-w) (2 blocks, from #38)
- [Temporal-Order Diagnostic](#temporal-order-diagnostic) (5 blocks, from #40)
- [Number of Clusters](#number-of-clusters) (1 block, from #45)
- [Comparison with Non-RBM Baselines](#comparison-with-non-rbm-baselines) (3 blocks, from #46)
- [Walking-Speed Classification on Two Gait Cohorts](#walking-speed-classification-on-two-gait-cohorts) (5 blocks, from #49)
- [Robustness to the Tuning Split](#robustness-to-the-tuning-split) (4 blocks, from #54)
- [Discussion](#discussion) (4 blocks, from #58)
- [Conclusion](#conclusion) (2 blocks, from #62)
- [Implementation Details](#implementation-details) (1 block, from #64)
- [Window-Length and Hidden-Size Ablation](#window-length-and-hidden-size-ablation) (3 blocks, from #65)
- [Supplementary: All-Cluster Kinematic Breakdown](#supplementary-all-cluster-kinematic-breakdown) (1 block, from #68)
- [Clustering Baselines and Use of the Recurrent Connection](#clustering-baselines-and-use-of-the-recurrent-connection) (3 blocks, from #69)
- [Learned Variance versus Recurrence](#learned-variance-versus-recurrence) (2 blocks, from #72)
- [Training Objective and Gradient Verification](#training-objective-and-gradient-verification) (3 blocks, from #74)
- [Experimental Configuration](#experimental-configuration) (2 blocks, from #77)

## Preamble

### 1. document…

FIND:
```latex
\raggedbottom
\begin{document}
```

REPLACE WITH:
```latex
\raggedbottom
\input{revcolors}
\begin{document}
```

## Abstract

### 2. abstract Biomechanical movement recordings are continuous, high-dimens…

FIND:
```latex
\begin{abstract}
Biomechanical movement recordings are continuous, high-dimensional time series, and analyzing them without manually labeling them may benefit from representations that capture how movements evolve over time. Most unsupervised representation-learning pipelines, however, treat each observation frame independently and discard this temporal structure, while few studies have adapted energy-based models that could capture it to biomechanical signals. So, this paper turns the Recurrent Temporal Restricted Boltzmann Machine (RTRBM), a recurrent energy-based model, into an unsupervised encoder that maps windows of movement data to fixed-length embeddings, and tests what its recurrent structure contributes. We adapt the model to continuous-valued signals, stack it into a deep architecture, and integrate it into the SIT-FUSE segmentation pipeline. We evaluate the embeddings on simulated musculoskeletal reaching and on two real gait datasets, using clustering, reconstruction, and walking-speed classification of unseen subjects, and compare them against non-recurrent and non-probabilistic baselines, including a control that removes the recurrent connection. Clustering the embeddings recovers movement structure tied to progress toward the target without any labels, which also transfers to unseen episodes, although $k$-means on the raw windows recovers the same structure equally well. On gait data, the embeddings give higher random-forest accuracy than PCA and autoencoder baselines in a cohort of 57 subjects, and than three of the four baselines in a cohort of 14 subjects. Freezing the learned variance shrinks this advantage in the larger cohort and removes it in the smaller one. However, removing the recurrent connection does not yield a measurable loss on the reaching task or in the smaller gait cohort. In the larger cohort, removing it lowers accuracy by 0.025 to 0.035. This gain survives shuffling the frames of each test window but loses significance when we re-select the learning rate for each split, and the recurrent input to the hidden units is only 2--7\% as large as the input from the data. Simple per-channel summary statistics also classify walking speed at least as well as the embeddings. The model is therefore a working, verified encoder for SIT-FUSE, but the evidence for a benefit of temporal modeling is weak. Our baselines are PCA, autoencoders and hand-crafted statistics; we do not compare against more recent self-supervised temporal encoders.
\end{abstract}
```

REPLACE WITH:
```latex
\begin{abstract}
Biomechanical movement recordings are continuous, high-dimensional time series, and analyzing them without manually labeling them \RA{may benefit from} representations that capture how movements evolve over time. Most unsupervised representation-learning pipelines, however, treat each observation frame independently and discard this temporal structure, \RA{while few studies have adapted} energy-based models that could capture it to biomechanical signals. So, this paper \RA{turns} the Recurrent Temporal Restricted Boltzmann Machine (RTRBM), a recurrent energy-based model, into an unsupervised encoder that maps windows of movement data to fixed-length embeddings, and tests what its recurrent structure contributes. We adapt the model to continuous-valued signals, stack it into a deep architecture, and integrate it into the SIT-FUSE segmentation pipeline. We evaluate the embeddings on simulated musculoskeletal reaching and on two real gait datasets, using clustering, reconstruction, and walking-speed classification of unseen subjects, and compare them against non-recurrent and non-probabilistic baselines, including a control that removes the recurrent connection. Clustering the embeddings recovers movement structure tied to progress toward the target without any labels, \RA{which also} transfers to unseen \RB{episodes, although $k$-means on the raw windows recovers the same structure equally well.} On gait data, the embeddings \RA{give higher random-forest accuracy than} PCA and autoencoder baselines \RA{in} a \RA{cohort of 57 subjects, and than three of the four baselines in a cohort of 14 subjects.} \RC{Freezing the learned variance shrinks this advantage in the larger cohort and removes it in the smaller one.} However, removing the recurrent connection does not yield a measurable loss on the reaching \RA{task or in the smaller gait cohort. In the larger cohort,} \RB{removing it lowers accuracy by 0.025 to 0.035. This} \RA{gain survives shuffling the frames of each test} \RB{window but loses significance when we re-select the learning rate for each split,} \RA{and} \RB{the recurrent input to the hidden units is} \RA{only} \RB{2--7\% as large as the input from the data.} \RA{Simple} per-channel summary statistics \RA{also} classify walking speed at least as well as the embeddings. The model is therefore a working, verified encoder for SIT-FUSE, \RA{but the evidence for} a benefit of \RA{temporal modeling is weak. Our baselines are PCA, autoencoders} and \RA{hand-crafted statistics; we do not compare against more recent self-supervised temporal encoders.}
\end{abstract}
\revisionnote
```

## Introduction

### 3. Biomechanical time series are high-dimensional, continuous, and inhere…

FIND:
```latex
Biomechanical time series are high-dimensional, continuous, and inherently sequential. As features like joint kinematics and contact forces evolve in ways that reflect an underlying motor plan, a movement carries much of its information across time. Therefore, treating each observation as an independent sample takes away that structure and reduces a movement to simply a set of disconnected snapshots.
```

REPLACE WITH:
```latex
Biomechanical time series are high-dimensional, continuous, and inherently sequential. As features like joint kinematics and contact forces evolve in ways that reflect an underlying motor plan, a movement \RA{carries much of its information} across time. Therefore, treating each observation as an independent sample takes away that structure and reduces a movement to simply a set of disconnected snapshots.
```

### 4. The typical fix for this has been supervision, by training a classifie…

FIND:
```latex
The typical fix for this has been supervision, by training a classifier to predict movement phases from annotated recordings \citep{altimemy2022deeplearningmovement}. However, exhaustively hand-labeling recordings is costly, and models trained on labeled recordings often degrade when the sensor placement, device, or subject population changes \citep{chakma2023domain,dhekane2024transfer}. Meanwhile, unsupervised methods that can directly find temporal structure from raw data reduce the effort required to produce labels and shift that effort toward interpreting the structure a model finds. This motivates our unsupervised approach.
```

REPLACE WITH:
```latex
The typical fix for this has been supervision, by training a classifier to predict movement phases from annotated recordings \citep{altimemy2022deeplearningmovement}. However, exhaustively hand-labeling recordings is costly, and models trained on labeled recordings often degrade when the sensor placement, device, or subject population changes \citep{chakma2023domain,dhekane2024transfer}. Meanwhile, unsupervised methods that can directly find temporal structure from raw data \RA{reduce} the effort required to produce \RA{labels and shift that effort toward} interpreting the structure a model finds. This motivates \RA{our} unsupervised \RA{approach.}
```

### 5. Restricted Boltzmann Machines (RBMs) are undirected energy-based model…

FIND:
```latex
Restricted Boltzmann Machines (RBMs) are undirected energy-based models used in unsupervised representation learning \citep{hinton2006fast}; stacking them into Deep Belief Networks (DBNs) trained layer-by-layer helps to pull out abstract features \citep{hinton2006fast}. Feeding these hidden representations into downstream clustering is the approach SIT-FUSE \citep{lahaye2021sitfuse} takes for self-supervised segmentation of remote sensing imagery; the code here is a sequence-aware extension of that pipeline, and we use biomechanical reaching trajectories and gait data to validate it. Every standard RBM processes each input frame by itself. Nothing conditions the hidden state at time $t$ on what the model saw at $t{-}1$, so no temporal context carries forward.
```

REPLACE WITH:
```latex
Restricted Boltzmann Machines (RBMs) are undirected energy-based models used in unsupervised representation learning \citep{hinton2006fast}; stacking them into Deep Belief Networks (DBNs) trained layer-by-layer helps to pull out abstract features \citep{hinton2006fast}. Feeding these hidden representations into downstream clustering is the approach SIT-FUSE \citep{lahaye2021sitfuse} takes for self-supervised segmentation of remote sensing imagery; the code here is a sequence-aware extension of that pipeline, and we use biomechanical reaching trajectories \RA{and gait data} to validate it. Every standard RBM processes each input frame by itself. Nothing conditions the hidden state at time $t$ on what the model saw at $t{-}1$, so no temporal context carries forward.
```

### 6. The Recurrent Temporal Restricted Boltzmann Machine sutskever2008recur…

FIND:
```latex
The Recurrent Temporal Restricted Boltzmann Machine \citep{sutskever2008recurrent} closes that gap (Figure~\ref{fig:architectures}). It augments the RBM with a learned hidden-to-hidden weight matrix $\mathbf{W}'$ that carries mean-field hidden probabilities forward in time, modulating the hidden bias at each step. It defines a generative distribution over whole sequences, and the original RTRBM paper showed that it generates more realistic motion-capture sequences and bouncing-ball videos than the temporal RBM (TRBM) it modifies \citep{sutskever2008recurrent}. Its motion-capture experiments used Gaussian visible units with a fixed unit variance. Biomechanical recordings combine joint angles, velocities, and muscle activations whose variability differs from channel to channel, so we extend the model with a learned per-feature variance, which requires care in how we train the variance \citep{cho2011improved} and improves held-out reconstruction (\S\ref{sec:modelcomp}). So far, studies have applied temporal RBMs to human movement mainly to generate, predict, or fill in motion-capture sequences \citep{taylor2011two,sukhbaatar2011robust,sutskever2008recurrent}. To our knowledge, no prior work uses them as unsupervised encoders that turn windows of biomechanical signals into fixed-length embeddings for clustering, which is the role we develop here.
```

REPLACE WITH:
```latex
The Recurrent Temporal Restricted Boltzmann Machine \citep{sutskever2008recurrent} closes that gap (Figure~\ref{fig:architectures}). It augments the RBM with a learned hidden-to-hidden weight matrix $\mathbf{W}'$ that carries mean-field hidden probabilities forward in time, modulating the hidden bias at each step. It defines a generative distribution over whole sequences, and the original RTRBM paper showed that it generates more realistic motion-capture sequences and bouncing-ball videos than the temporal RBM (TRBM) it modifies \citep{sutskever2008recurrent}. Its motion-capture experiments used Gaussian visible units with a fixed unit variance. Biomechanical recordings combine joint angles, velocities, and muscle activations whose variability differs from channel to channel, so we extend the model with a learned per-feature variance, which requires care in how \RA{we train} the variance \citep{cho2011improved} and improves held-out reconstruction (\S\ref{sec:modelcomp}). \RA{So far, studies} have \RA{applied temporal RBMs} to human movement mainly to generate, predict, or fill in motion-capture sequences \citep{taylor2011two,sukhbaatar2011robust,sutskever2008recurrent}. To our knowledge, \RA{no prior work uses them} as unsupervised encoders that turn windows of biomechanical signals into fixed-length embeddings for clustering, which is the role we develop here.
```

### 7. A related model, known as the RNN-RBM boulanger2012modeling , conditio…

FIND:
```latex
A related model, known as the RNN-RBM \citep{boulanger2012modeling}, conditions each RBM in the sequence on the hidden state of a separate RNN. This gives it more expressive power, but also makes it harder to train and requires separate optimization of the RNN and RBM components. The RTRBM's single recurrent matrix is a simpler inductive bias that suits the short windows we use here (20 frames for reaching, 30 for gait).
```

REPLACE WITH:
```latex
A related model, known as the RNN-RBM \citep{boulanger2012modeling}, conditions each RBM in the sequence on the hidden state of a \RA{separate RNN.} This gives it more expressive power, but also makes it harder to train and requires separate optimization of the RNN and RBM components. The RTRBM's single recurrent matrix is a simpler inductive bias that suits the short windows \RA{we use here (20 frames for reaching, 30 for gait).}
```

### 8. tikzpicture % Three ways to add memory to an RBM. (a) A standard RBM h…

FIND:
```latex
\end{tikzpicture}%
}
\caption{Three ways to add memory to an RBM. (a) A standard RBM has no temporal connection; each frame is modeled independently. (b) The RTRBM used in this work reuses its own hidden units as the recurrent signal: $h_{t-1}$ sets the hidden bias at $t$ through a single learned weight matrix $W'$ (red). (c) The RNN-RBM keeps a separate recurrent state $r_t$, updated from the current frame and the previous $r$, which then sets the RBM's bias one step ahead (teal). This makes it more expressive and adds a second set of parameters to train and coordinate.}
\label{fig:architectures}
\end{figure}
```

REPLACE WITH:
```latex
\end{tikzpicture}%
}
\caption{Three ways to add memory to an RBM. (a) A standard RBM has no temporal connection; each frame is modeled independently. (b) The RTRBM used in this work reuses its own hidden units as the recurrent signal: $h_{t-1}$ sets the hidden bias at $t$ through a single learned weight matrix $W'$ (red). (c) The RNN-RBM keeps a separate recurrent state $r_t$, updated from the current frame and the previous $r$, which then sets the RBM's bias one step ahead \RA{(teal). This makes it} more \RA{expressive and adds} a second set of parameters to train and coordinate.}
\label{fig:architectures}
\end{figure}
```

### 9. This paper describes how we developed the RTRBM into a working tempora…

FIND:
```latex
This paper describes how we developed the RTRBM into a working temporal encoder for SIT-FUSE. We implement the Bernoulli RTRBM and a Gaussian-visible variant with a learned per-feature variance \citep{cho2011improved}, trained with a two-phase variance schedule, gradient clipping, and a sampled negative particle that keep training stable on continuous multichannel signals. We stack RTRBM layers into a Recurrent Temporal Deep Belief Network (RTDBN) that turns each movement window into one fixed-length embedding by temporal mean pooling, with windowing that never spans two recordings. The implementation follows Learnergy's conventions, and its training gradients agree with exact maximum likelihood on small enumerable models. Our work is also integrated into SIT-FUSE as a selectable encoder. We evaluate it on simulated reaching trajectories from MyoSuite \citep{myosuite2022}, where $k$-means clusters of embeddings are organized around target distance and closing rate (as are $k$-means clusters of the raw windows), as well as on two real gait cohorts, where we classify walking speed in unseen subjects against PCA, autoencoder and summary-statistics baselines. We then test what the recurrent connection itself contributes (\S\ref{sec:wprime}, \S\ref{sec:order}).
```

REPLACE WITH:
```latex
This paper describes how we developed the RTRBM into a working temporal encoder for SIT-FUSE. We implement the Bernoulli RTRBM and a Gaussian-visible variant with a learned per-feature variance \citep{cho2011improved}, trained with a two-phase variance schedule, gradient clipping, and a sampled negative particle that keep training stable on continuous multichannel signals. We stack RTRBM layers into a Recurrent Temporal Deep Belief Network (RTDBN) that turns each movement window into one fixed-length embedding by temporal mean pooling, with windowing that never spans two recordings. The implementation follows Learnergy's conventions, and its training gradients agree with exact maximum likelihood on small enumerable models. Our work is also integrated into SIT-FUSE as a selectable encoder. We evaluate it on simulated reaching trajectories from MyoSuite \citep{myosuite2022}, where $k$-means clusters of embeddings are organized around target distance and closing \RB{rate (as are $k$-means clusters of the raw windows),} as well as on two real gait cohorts, where \RA{we classify} walking speed in unseen subjects \RA{against PCA, autoencoder} and \RA{summary-statistics baselines. We then test what} the recurrent connection itself \RA{contributes} (\S\ref{sec:wprime}\RA{, \S\ref{sec:order}}).
```

### 10. This paper makes three specific contributions relative to earlier work…

FIND:
```latex
This paper makes three specific contributions relative to earlier work on temporal RBMs. It turns the RTRBM into an unsupervised window encoder for biomechanical signals, it provides an implementation in Learnergy and SIT-FUSE with training gradients verified against exact maximum likelihood (Appendix~\ref{app:verify}), and it measures what the recurrence and the learned variance each contribute. On gait, a random-forest probe classifies the resulting 64-dimensional embeddings more accurately than PCA and autoencoder embeddings. However, this advantage depends on the learned variance more than on the recurrence, and per-channel summary statistics do at least as well.
```

REPLACE WITH:
```latex
\RC{This paper makes three specific contributions relative to earlier work on temporal RBMs. It turns the RTRBM into an unsupervised window encoder for biomechanical signals, it provides an implementation in Learnergy and SIT-FUSE with training gradients verified against exact maximum likelihood (Appendix~\ref{app:verify}), and it measures what the recurrence and the learned variance each contribute. On gait, a random-forest probe classifies the resulting 64-dimensional embeddings more accurately than PCA and autoencoder embeddings. However, this advantage depends on the learned variance more than on the recurrence, and per-channel summary statistics do at least as well.}
```

## Restricted Boltzmann Machines

### 11. An RBM defines a joint distribution over visible units v R ^ n_v and b…

FIND:
```latex
An RBM defines a joint distribution over visible units $\mathbf{v} \in \mathbb{R}^{n_v}$ and binary hidden units $\mathbf{h} \in \{0,1\}^{n_h}$ through the energy:
\begin{equation}
E(\mathbf{v}, \mathbf{h}) =
-\mathbf{v}^{\top}\mathbf{a}
- \mathbf{h}^{\top}\mathbf{b}
- \mathbf{v}^{\top}\mathbf{W}\mathbf{h}
\label{eq:rbm_energy}
\end{equation}
where $\mathbf{a}$, $\mathbf{b}$ are bias vectors and $\mathbf{W}$ is the weight matrix. The bipartite structure makes block Gibbs sampling tractable, and Contrastive Divergence \citep{hinton2002training} learns the parameters by running a $k$-step Gibbs chain from a data point to approximate the model expectation.
```

REPLACE WITH:
```latex
An RBM defines a joint distribution over visible units $\mathbf{v} \in \mathbb{R}^{n_v}$ and binary hidden units $\mathbf{h} \in \{0,1\}^{n_h}$ through the energy:
\begin{equation}
E(\mathbf{v}, \mathbf{h}) =
-\mathbf{v}^{\top}\mathbf{a}
- \mathbf{h}^{\top}\mathbf{b}
- \mathbf{v}^{\top}\mathbf{W}\mathbf{h}
\label{eq:rbm_energy}
\end{equation}
where $\mathbf{a}$, $\mathbf{b}$ are bias vectors and $\mathbf{W}$ is the weight matrix. The bipartite structure makes block Gibbs sampling tractable, and Contrastive Divergence \citep{hinton2002training} \RA{learns the parameters by running} a $k$-step Gibbs chain from a data point to approximate the model expectation.
```

## Training RTVarianceGaussianRBM

### 12. Following the two-phase schedule of cho2011improved , we freeze at 1 f…

FIND:
```latex
Following the two-phase schedule of \citet{cho2011improved}, we freeze $\boldsymbol{\sigma}$ at 1 for 15 epochs while $\mathbf{W}$, $\mathbf{W}'$, $\mathbf{a}$, $\mathbf{b}$, and $\mathbf{h}_0$ stabilize, then unfreeze it for 15 more. We also clip gradients (global max norm $1.0$) and clamp $\sigma_i \in [0.1, 10.0]$ after every optimizer step.
```

REPLACE WITH:
```latex
\RA{Following} the two-phase schedule of \citet{cho2011improved}\RA{, we freeze} $\boldsymbol{\sigma}$ at 1 for 15 epochs while $\mathbf{W}$, $\mathbf{W}'$, $\mathbf{a}$, $\mathbf{b}$, and $\mathbf{h}_0$ stabilize, then \RA{unfreeze it} for 15 more. We also clip gradients (global max norm $1.0$) and clamp $\sigma_i \in [0.1, 10.0]$ after every optimizer step.
```

### 13. We optimize directly as a standard deviation and initialize W and W ' …

FIND:
```latex
We optimize $\boldsymbol{\sigma}$ directly as a standard deviation and initialize $\mathbf{W}$ and $\mathbf{W}'$ from $\mathcal{N}(0, 0.01^2)$, all bias vectors ($\mathbf{a}$, $\mathbf{b}$, $\mathbf{h}_0$) at zero, and $\boldsymbol{\sigma}$ at $\mathbf{1}$. We use plain SGD, with batch size 32, on CPU. We selected each model's learning rate by a grid search on validation reconstruction MSE on a single split (seed 42; \S\ref{sec:tuning} reports its overlap with the test sets and a per-split re-selection), which was 1.0 for the canonical and $\mathbf{W}'=0$ models, 0.3 for the fixed-variance Gaussian model, and 0.1 for the Bernoulli model. In the canonical model, we multiply the learning rate of $\mathbf{W}'$ and $\mathbf{h}_0$ by 0.01, a value we selected on the reach data and keep on the gait data. As a secondary gait model, we also report a multiplier of 1, which we chose because it beat the $\mathbf{W}'=0$ model in walking-speed accuracy on the cohort-1 development splits (\S\ref{sec:gaitdata}); that choice used labels of subjects who also appear in the reported test sets. \S\ref{sec:mult} examines whether the recurrence results depend on this multiplier. Unless stated otherwise, every result below covers ten seeds (1--10); the seed controls the 70/15/15 episode split, weight initialization, and $k$-means initialization, and we pair models by seed (same split). We report mean $\pm$ SD and paired differences with 95\% bootstrap confidence intervals over splits; because the test sets of different splits overlap, \S\ref{sec:inference} adds subject- and episode-level intervals.
```

REPLACE WITH:
```latex
\RA{We optimize} $\boldsymbol{\sigma}$ directly as a standard \RA{deviation and initialize} $\mathbf{W}$ and $\mathbf{W}'$ from $\mathcal{N}(0, 0.01^2)$\RA{,} all bias vectors ($\mathbf{a}$, $\mathbf{b}$, $\mathbf{h}_0$) \RA{at zero, and} $\boldsymbol{\sigma}$ \RA{at} $\mathbf{1}$. We use plain SGD, with batch size 32, on CPU. We selected each model's learning rate by a grid search on validation reconstruction \RA{MSE on a single split (seed 42; \S\ref{sec:tuning} reports its overlap with the test sets and a per-split re-selection),} which was 1.0 for the canonical and $\mathbf{W}'=0$ models, 0.3 for the fixed-variance Gaussian model, and 0.1 for the Bernoulli model. In the canonical model, \RA{we multiply} the learning rate of $\mathbf{W}'$ and $\mathbf{h}_0$ by \RB{0.01, a value we selected on the reach data and keep} on the gait \RB{data. As a secondary gait model, we also report a} multiplier \RB{of 1, which we chose because it beat the $\mathbf{W}'=0$ model in walking-speed accuracy on the cohort-1 development splits (\S\ref{sec:gaitdata}); that choice used labels of subjects who also appear in the reported test sets.} \RA{\S\ref{sec:mult} examines whether the recurrence results depend on this multiplier.} Unless stated otherwise, every result below \RA{covers} ten seeds (1--10); the seed controls the 70/15/15 episode split, weight initialization, and $k$-means initialization, and \RA{we pair} models by seed (same split). We report mean $\pm$ \RA{SD and} paired differences with 95\% bootstrap confidence \RA{intervals over splits; because the test sets of different splits overlap, \S\ref{sec:inference} adds subject- and episode-level} intervals.
```

### 14. We run CD-1 independently at each timestep, conditioned on the previou…

FIND:
```latex
We run CD-1 independently at each timestep, conditioned on the previous step's mean-field hidden probability $\hat{\mathbf{h}}_{t-1}$. Within each timestep's Gibbs step, we sample the visible units from their Gaussian conditional; this sample is the negative particle in the energy term, and the reconstruction-quality metric uses the conditional mean.
```

REPLACE WITH:
```latex
\RA{We run} CD-1 independently at each timestep, conditioned on the previous step's mean-field hidden probability $\hat{\mathbf{h}}_{t-1}$. Within \RA{each} timestep's Gibbs step, \RA{we sample} the visible \RA{units} from \RA{their} Gaussian conditional; this sample is the negative particle in the energy term, \RA{and} the reconstruction-quality metric uses the conditional mean.
```

## Recurrent Temporal Deep Belief Network

### 15. The RTDBN stacks RTRBM layers using greedy layer-wise pretraining hint…

FIND:
```latex
The RTDBN stacks RTRBM layers using greedy layer-wise pretraining \citep{hinton2006fast}. After the final layer, we collapse the temporal hidden states into a single embedding per window by mean pooling (Figure~\ref{fig:pipeline}):
\begin{equation}
\mathbf{e} = \frac{1}{T}\sum_{t=1}^T \hat{\mathbf{h}}_t
\label{eq:mean_pool}
\end{equation}
All experiments here use a single RTRBM layer; the code supports more layers, and this data scale does not need them.
```

REPLACE WITH:
```latex
The RTDBN stacks RTRBM layers using greedy layer-wise pretraining \citep{hinton2006fast}. After the final layer, we collapse the temporal hidden states into a single embedding per window by mean pooling (Figure~\ref{fig:pipeline}):
\begin{equation}
\mathbf{e} = \frac{1}{T}\sum_{t=1}^T \hat{\mathbf{h}}_t
\label{eq:mean_pool}
\end{equation}
All experiments here use a single RTRBM layer; \RA{the code supports} more \RA{layers, and} this data \RA{scale does not need them.}
```

### 16. tikzpicture The full RTDBN pipeline for a single window of length T . …

FIND:
```latex
\end{tikzpicture}
\caption{The full RTDBN pipeline for a single window of length $T$. Each frame $v_t$ passes through the RTRBM layer, whose recurrent connection carries information from preceding frames; mean pooling then turns the hidden sequence into one embedding per window, which $k$-means assigns to a cluster.}
\label{fig:pipeline}
\end{figure}
```

REPLACE WITH:
```latex
\end{tikzpicture}
\caption{The full RTDBN pipeline for a single window of length $T$\RA{. Each} frame $v_t$ passes through the RTRBM layer, whose recurrent connection carries information from preceding frames; \RA{mean pooling then turns} the hidden sequence into one embedding per window, which $k$-means assigns to a cluster.}
\label{fig:pipeline}
\end{figure}
```

## Clustering

### 17. We cluster the embeddings e _i with k -means ( k = 10 , 20 random rest…

FIND:
```latex
We cluster the embeddings $\{\mathbf{e}_i\}$ with $k$-means ($k = 10$, 20 random restarts) as a readout that we deliberately decouple from encoder training; SIT-FUSE's full pipeline normally uses the Invariant Information Clustering (IIC) loss \citep{ji2019invariant}.
```

REPLACE WITH:
```latex
We cluster the embeddings $\{\mathbf{e}_i\}$ with $k$-means ($k = 10$, 20 random \RA{restarts) as a readout that we deliberately decouple from encoder training; SIT-FUSE's full pipeline normally uses} the Invariant Information Clustering (IIC) loss \citep{ji2019invariant}\RA{.}
```

### 18. We also report silhouette score rousseeuw1987silhouettes , which measu…

FIND:
```latex
We also report silhouette score \citep{rousseeuw1987silhouettes}, which measures how much closer each point is to points in its own cluster than the points of other clusters, and normalized cluster entropy:
\begin{equation}
H_{\text{norm}} = -\frac{1}{\log k}\sum_{c=1}^k
\frac{n_c}{N}\log\frac{n_c}{N}
\label{eq:entropy}
\end{equation}
$H_{\text{norm}} = 1$ is uniform cluster sizes; $H_{\text{norm}} = 0$ is complete collapse. Because silhouette depends on embedding geometry, we also report (i) held-out per-channel $R^2 = 1 - \text{MSE}_c/\text{Var}_c$ of the mean reconstruction (reconstruction from sampled hidden states), which we summarize by its median over channels and by channel group (positions 0--19, velocities 20--39, tip position 40--42, reach error 43--45, muscle activations 46--79), and (ii) ridge-regression probes (penalty 1.0) that we fit on the train+validation embeddings and score by $R^2$ on the test embeddings. The probe targets are the change in reach error over the window (reach trend), mean joint speed, and the relative position of the window within its episode (episode progress). We also report the normalized mutual information (NMI) of the $k$-means clusters with ten equal-width bins of episode progress and with ten equal-frequency bins of the window-mean reach-error norm (reach distance), and we obtain a chance level by permuting the bin labels 100 times.
```

REPLACE WITH:
```latex
We also report silhouette score \citep{rousseeuw1987silhouettes}, which measures how much closer each point is to points in its own cluster than the points of other clusters, and normalized cluster entropy:
\begin{equation}
H_{\text{norm}} = -\frac{1}{\log k}\sum_{c=1}^k
\frac{n_c}{N}\log\frac{n_c}{N}
\label{eq:entropy}
\end{equation}
$H_{\text{norm}} = 1$ is uniform cluster sizes; $H_{\text{norm}} = 0$ is complete collapse. Because silhouette depends on embedding geometry, we also report (i) held-out per-channel $R^2 = 1 - \text{MSE}_c/\text{Var}_c$ of the mean reconstruction (reconstruction from sampled hidden states), \RA{which we summarize} by its median over channels and by channel group (positions 0--19, velocities 20--39, tip position 40--42, reach error 43--45, muscle activations 46--79), and (ii) ridge-regression probes (penalty 1.0) \RA{that we} fit on the train+validation embeddings and \RA{score} by $R^2$ on the test \RA{embeddings. The probe targets are} the change in reach error over the window (reach trend), mean joint speed, and the relative position of the window within its episode \RB{(episode progress).} We also report \RB{the} normalized mutual information (NMI) \RB{of} the $k$-means clusters \RB{with} ten \RB{equal-width bins of episode progress and with ten equal-frequency bins of the window-mean reach-error norm (reach distance), and we obtain a chance level by permuting the bin labels 100 times.}
```

## Data

### 19. We generate reaching data from the myoArmReachFixed-v0 environment in …

FIND:
```latex
We generate reaching data from the \texttt{myoArmReachFixed-v0} environment in MyoSuite \citep{myosuite2022}, which uses MuJoCo (Multi-Joint dynamics with Contact) \citep{todorov2012mujoco} to simulate a physiological upper-limb model on a fixed-target reaching task. We let 100 episodes run for 151 steps each, with an 80-dimensional observation vector made of joint positions (20), joint velocities (20), reach-site position (3), reach error (displacement between target and reach site) (3), and muscle activations (34).
```

REPLACE WITH:
```latex
We generate reaching data from the \texttt{myoArmReachFixed-v0} environment in MyoSuite \citep{myosuite2022}, which uses MuJoCo (Multi-Joint dynamics with Contact) \citep{todorov2012mujoco} to simulate a physiological upper-limb model on a fixed-target reaching task. We let 100 episodes run for 151 steps each, with an 80-dimensional observation \RA{vector made of} joint positions (20), joint velocities (20), reach-site position (3), reach error (displacement between target and reach site) (3), and muscle activations (34).
```

### 20. A momentum-biased random policy generates the actions. At each timeste…

FIND:
```latex
A momentum-biased random policy generates the actions. At each timestep, it draws an action from a Gaussian centered on a slowly adapting drift vector; if the previous step reduced the distance to the target, it nudges the drift vector toward the action that produced the improvement, and otherwise the drift decays back toward zero.
```

REPLACE WITH:
```latex
\RA{A} momentum-biased random \RA{policy generates the actions.} At each timestep, \RA{it draws} an action from a Gaussian centered on a \RA{slowly adapting} drift vector; if the previous step reduced the distance to the target, \RA{it nudges} the drift vector toward the action that produced the improvement, \RA{and otherwise the drift} decays back toward \RA{zero.}
```

### 21. We partition the episodes into 70 training, 15 validation, and 15 test…

FIND:
```latex
We partition the episodes into 70 training, 15 validation, and 15 test episodes, so overlapping windows from the same episode never cross a split boundary. We fit a StandardScaler (zero-mean, unit-variance per channel) on the training episodes and apply it to the validation and test data.
```

REPLACE WITH:
```latex
We partition \RA{the episodes} into 70 training, 15 validation, and 15 test episodes, \RA{so} overlapping windows from the same episode \RA{never} cross a split boundary. \RA{We fit a} StandardScaler (zero-mean, unit-variance per channel) \RA{on the} training episodes and \RA{apply it} to \RA{the} validation and test \RA{data.}
```

### 22. We extend SIT-FUSE's data pipeline to handle multi-trial biomechanical…

FIND:
```latex
We extend SIT-FUSE's data pipeline to handle multi-trial biomechanical recordings. We apply a causal sliding window of length $T$ within each episode before pooling.
```

REPLACE WITH:
```latex
We extend SIT-FUSE's data pipeline to handle multi-trial biomechanical recordings. \RA{We apply a} causal sliding window of length $T$ within each episode before pooling.
```

## Software Implementation, Verification and Integration with SIT-FUSE

### 23. Library. We implement the temporal models as Learnergy classes, namely…

FIND:
```latex
\paragraph{Library.} We implement the temporal models as Learnergy classes, namely \texttt{RTRBM} (Bernoulli), \texttt{RTGaussianRBM} (fixed variance), \texttt{RTVarianceGaussianRBM} (learned per-feature variance), and \texttt{RTDBN}, which stacks RTRBM layers greedily.
```

REPLACE WITH:
```latex
\paragraph{Library.} \RA{We implement the} temporal models as Learnergy \RA{classes, namely} \texttt{RTRBM} (Bernoulli), \texttt{RTGaussianRBM} (fixed variance), \texttt{RTVarianceGaussianRBM} (learned per-feature variance), and \texttt{RTDBN}, which stacks RTRBM layers greedily.
```

### 24. Verification. We checked the training gradients against exact maximum …

FIND:
```latex
\paragraph{Verification.} We checked the training gradients against exact maximum likelihood on models small enough to enumerate (Appendix~\ref{app:verify}). Including the path through the recurrent chain, the code's gradient matches the exact log-likelihood gradient to machine precision for the Bernoulli model and within sampling error for the learned-variance model (cosine similarity $1.00000$). The conditionals implied by the joint energy equal those the classes sample from.
```

REPLACE WITH:
```latex
\paragraph{Verification.} We checked the training gradients against exact maximum likelihood on \RC{models small enough to enumerate (Appendix~\ref{app:verify}). Including the path} through the recurrent \RC{chain, the code's gradient matches the exact log-likelihood gradient to machine precision for the Bernoulli model and within sampling error for the learned-variance model (cosine similarity $1.00000$).} The conditionals implied by the joint energy equal those the classes sample from.
```

## Real Gait Data and Probe Protocol

### 25. To test the embeddings outside simulation, we use two independent huma…

FIND:
```latex
To test the embeddings outside simulation, we use two independent human gait cohorts where the task is to classify walking speed (three classes, chance $= 0.333$) from joint-angle windows of subjects the encoders never saw during training. Cohort~1 contains 57 subjects walking at three speeds (0.5, 0.75 and 1.0\,m/s), with 66 inertial-sensor-derived joint-angle channels at 60\,Hz \citep{katmah2026multimodal,pollard2026physionet}. Cohort~2 is the dataset of \citet{bailey2021validity}, released through SimTK \citep{bailey2021simtk}, with 14 healthy adults walking on a treadmill at 70\%, 100\%, and 130\% of their preferred speed and IMU-driven joint angles from inverse kinematics at 60\,Hz; we keep the 18 rotational channels that vary by more than one degree (a label-free rule) and drop the first five seconds of each trial.
```

REPLACE WITH:
```latex
To test the embeddings outside \RA{simulation,} we use two independent human gait \RA{cohorts where} the task is to classify walking speed (three classes, chance $= 0.333$) from joint-angle windows of subjects \RA{the encoders never saw during} training. Cohort~1 contains 57 subjects walking at three speeds (0.5, 0.75 and 1.0\,m/s), with 66 inertial-sensor-derived joint-angle channels at 60\,Hz \citep{katmah2026multimodal,pollard2026physionet}. Cohort~2 is the dataset of \citet{bailey2021validity}, released through SimTK \citep{bailey2021simtk}\RA{, with} 14 healthy adults walking on a treadmill at 70\%, 100\%, and 130\% of their preferred \RA{speed and} IMU-driven joint angles from inverse \RB{kinematics at 60\,Hz;} we keep the 18 rotational channels that vary by more than one degree (a label-free rule) and drop the first five seconds of each trial.
```

### 26. We cut non-overlapping windows of T=30 frames and standardize them wit…

FIND:
```latex
We cut non-overlapping windows of $T=30$ frames and standardize them with training-subject statistics. We split at the subject level (70/15/15 for cohort~1; 10/2/2 subjects for cohort~2) and use ten splits per cohort, seeds 1--10 for cohort~2 and seeds 11--20 for cohort~1. A split has on average 14{,}468 training, 2{,}813 validation and 2{,}815 test windows in cohort~1 and 25{,}764, 5{,}174 and 5{,}159 in cohort~2, and the three speed classes are balanced (33--34\% of all windows each and at least 31.6\% of every test set). We used seeds 1--10 of cohort~1 during development, then held out seeds 11--20 as a replication set and specified their main contrasts (against $\mathbf{W}'=0$ and the learned baselines) before running them. Those contrasts concerned the $1\times$ model; we ran the canonical model on the same splits. We train every learned encoder for 30 epochs; the RTRBM variants use the schedule of \S\ref{sec:training} and a learning rate chosen only from validation reconstruction error (0.1 for cohort~1 and 0.3 for cohort~2), and the autoencoders use the learning rate selected on the reach data ($10^{-3}$). Every encoder summarizes a window by a single vector (Table~\ref{tab:dims}). Frame-wise PCA keeps $\min(64, n_{\text{channels}})$ components per frame, so its embedding has 64 dimensions in cohort~1 but only 18 in cohort~2. The training-free baseline's embedding is the per-channel mean, standard deviation, minimum and maximum over the window (264 features for cohort~1 and 72 for cohort~2). We fit two probes, logistic regression and a random forest (40 trees), on the frozen embeddings and score them by test accuracy on unseen subjects.
```

REPLACE WITH:
```latex
\RA{We cut} non-overlapping \RA{windows of} $T=30$ \RA{frames and standardize them} with training-subject \RB{statistics.} \RA{We split} at the subject level (70/15/15 for cohort~1; 10/2/2 subjects for \RA{cohort~2) and use} ten splits per \RA{cohort, seeds 1--10 for cohort~2 and seeds 11--20 for cohort~1.} \RB{A split has on average 14{,}468 training, 2{,}813 validation and 2{,}815 test windows in cohort~1 and 25{,}764, 5{,}174 and 5{,}159 in cohort~2, and the three speed classes are balanced (33--34\% of all windows each and at least 31.6\% of every test set).} \RA{We used seeds 1--10 of cohort~1 during development, then held out seeds 11--20 as} a \RA{replication set and specified their main contrasts (against $\mathbf{W}'=0$ and the learned baselines) before running them.} \RB{Those contrasts concerned the $1\times$ model; we ran the canonical model on the same splits.} \RA{We train every learned encoder for 30 epochs; the} RTRBM variants \RA{use} the schedule of \S\ref{sec:training} and a learning rate chosen only from validation reconstruction error (0.1 for \RA{cohort~1 and} 0.3 for \RA{cohort~2), and the autoencoders use the learning rate selected on the reach data ($10^{-3}$). Every encoder summarizes a window by a single vector (Table~\ref{tab:dims}). Frame-wise PCA keeps $\min(64, n_{\text{channels}})$ components per frame, so its embedding has 64 dimensions in cohort~1 but only 18 in cohort~2.} The training-free \RA{baseline's} embedding is the per-channel mean, standard deviation, minimum and maximum over the window \RA{(264} features for cohort~1 and 72 for cohort~2). \RA{We} fit \RA{two probes,} logistic regression and a random forest (40 \RA{trees), on the frozen embeddings and score them by test accuracy on unseen subjects.}
```

### 27. table [h] Input size and embedding dimension of each encoder. Compress…

FIND:
```latex
\begin{table}[h]
\caption{Input size and embedding dimension of each encoder. Compression is the number of input values per window ($T=30$ frames times the number of channels) divided by the embedding dimension.}
\label{tab:dims}
\begin{center}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccl}
\toprule
 & \multicolumn{2}{c}{Cohort 1 (66 ch., 1980 values)} & Cohort 2 (18 ch., 540 values) & Window summary \\
 & dim. & compr. & dim. / compr. & \\
\midrule
RTRBM (all $\mathbf{W}'$ settings), MLP-AE, GRU-AE & 64 & $31\times$ & 64 / $8.4\times$ & time mean of a 64-unit per-frame state \\
PCA, frame-wise & 64 & $31\times$ & 18 / $30\times$ & time mean of per-frame scores \\
PCA, window & 64 & $31\times$ & 64 / $8.4\times$ & flattened window \\
Summary statistics & 264 & $7.5\times$ & 72 / $7.5\times$ & four statistics per channel \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[h]
\caption{\RA{Input size and embedding dimension of each encoder. Compression is the number of input values per window ($T=30$ frames times the number of channels) divided by the embedding dimension.}}
\label{tab:dims}
\begin{center}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccl}
\toprule
 & \multicolumn{2}{c}{\RA{Cohort 1 (66 ch., 1980 values)}} & \RA{Cohort 2 (18 ch., 540 values)} & \RA{Window summary} \\
 & \RA{dim.} & \RA{compr.} & \RA{dim. / compr.} & \\
\midrule
\RA{RTRBM (all $\mathbf{W}'$ settings), MLP-AE, GRU-AE} & \RA{64} & \RA{$31\times$} & \RA{64 / $8.4\times$} & \RA{time mean of a 64-unit per-frame state} \\
\RA{PCA, frame-wise} & \RA{64} & \RA{$31\times$} & \RA{18 / $30\times$} & \RA{time mean of per-frame scores} \\
\RA{PCA, window} & \RA{64} & \RA{$31\times$} & \RA{64 / $8.4\times$} & \RA{flattened window} \\
\RA{Summary statistics} & \RA{264} & \RA{$7.5\times$} & \RA{72 / $7.5\times$} & \RA{four statistics per channel} \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

## Subject- and Episode-Level Uncertainty

### 28. Splits are random partitions of a small pool, so the same subjects (ep…

FIND:
```latex
Splits are random partitions of a small pool, so the same subjects (episodes) recur in the test sets of several splits. In the reported splits, 48 of the 57 cohort-1 subjects appear in at least one test set (one to four times), as do 11 of the 14 cohort-2 subjects (one to three times) and 85 of the 100 reach episodes. Intervals that treat the ten splits as independent therefore understate the uncertainty. For each gait contrast, we average each subject's accuracy difference between two encoders over that subject's test appearances, then report the mean over subjects, a 95\% percentile bootstrap interval over subjects (10{,}000 resamples) and a two-sided sign-flip permutation $p$-value (100{,}000 flips). These intervals summarize variation across evaluated subjects conditional on the fitted evaluation runs; overlapping training sets may induce additional dependence. For the reach probes we resample episodes instead and recompute every split's $R^2$ (10{,}000 resamples); the $p$-value is the two-sided bootstrap tail probability, which cannot fall below about $10^{-4}$. We apply Holm correction within three families of contrasts, namely the four learned baselines per probe and cohort, the probes of the $\mathbf{W}'=0$ contrast (two for gait, three for reach), and the four cohort-by-probe cells for the summary statistics. All gait intervals in \S\ref{sec:gait}, \S\ref{sec:mult} and \S\ref{sec:order} are subject-level. For the contrasts in \S\ref{sec:gait}, the split-level analysis reaches the same conclusions with two exceptions. The cohort-2 random-forest contrast with window PCA is significant only at the split level (canonical model $+0.043$, $1\times$ model $+0.051$; Holm $p=0.018$ for both), and the canonical model's cohort-1 linear-probe contrast with $\mathbf{W}'=0$ is significant only at the subject level (split level $+0.026$, Holm $p=0.075$).
```

REPLACE WITH:
```latex
\RA{Splits} are \RA{random partitions of a small pool, so the same subjects (episodes) recur in the test sets of several splits. In the reported splits, 48 of the 57 cohort-1 subjects appear in at least one test set (one to four times), as do 11 of the 14 cohort-2 subjects (one to three times) and 85 of the 100 reach episodes. Intervals that treat} the ten splits \RA{as independent therefore understate the uncertainty. For each gait contrast, we average each subject's accuracy difference between two encoders over that subject's test appearances, then report the mean over subjects, a} 95\% \RA{percentile} bootstrap \RA{interval over subjects (10}{\RA{,}}\RA{000 resamples) and a two-sided sign-flip permutation $p$-value (100}{\RA{,}}\RA{000 flips). These} intervals \RA{summarize variation across evaluated subjects conditional on the fitted evaluation runs; overlapping training sets may induce additional dependence. For the reach probes we resample episodes instead} and \RA{recompute every split's $R^2$ (10}{\RA{,}}\RA{000 resamples); the $p$-value is the two-sided bootstrap tail probability, which cannot fall below about $10^{-4}$. We apply} Holm \RA{correction within three families of contrasts, namely the four learned baselines per probe and cohort, the probes of the $\mathbf{W}'=0$ contrast (two for gait, three for reach), and the four cohort-by-probe cells for the summary statistics. All gait intervals in \S\ref{sec:gait}, \S\ref{sec:mult} and \S\ref{sec:order} are subject-level. For the contrasts in \S\ref{sec:gait}, the split-level analysis reaches the same} \RB{conclusions with two exceptions. The} \RA{cohort-2 random-forest contrast with window PCA is significant} \RB{only} \RA{at the split} \RB{level (canonical model $+0.043$, $1\times$ model $+0.051$; Holm $p=0.018$ for both), and the canonical model's cohort-1 linear-probe contrast with $\mathbf{W}'=0$ is significant only at the subject level (split level $+0.026$, Holm $p=0.075$).}
```

## Model Comparison

### 29. We run three RTRBM variants at n_v = 80 , n_h = 64 , CD-1, T = 20 , fo…

FIND:
```latex
We run three RTRBM variants at $n_v = 80$, $n_h = 64$, CD-1, $T = 20$, for 30 epochs and ten seeds, with three visible-unit parameterizations, namely Bernoulli units on min--max scaled data and fixed-variance and learned-variance Gaussian units on standardized data. Aggregate MSE is not comparable across these (we compute the Bernoulli model's MSE against binary samples, and its data have a different scale), so we compare held-out per-channel $R^2$ computed from the mean reconstruction. The Bernoulli model reaches a median $R^2$ of $0.09 \pm 0.03$, the fixed-variance Gaussian model $0.57 \pm 0.02$, and RTVarianceGaussianRBM $0.61 \pm 0.01$. The paired difference between the learned- and fixed-variance models is $+0.04$ (95\% CI $[+0.025, +0.056]$) in median $R^2$ and $-189$ in held-out MSE ($539 \pm 27$ versus $728 \pm 21$; CI $[-199, -177]$). With the learned variance, joint kinematics reconstruct well (median $R^2$ 0.86 for positions and 0.76 for velocities) and muscle activations moderately (0.56) (Figure~\ref{fig:mse_comparison}).
```

REPLACE WITH:
```latex
We run three RTRBM variants at $n_v = 80$, $n_h = 64$, CD-1, $T = 20$, for 30 epochs and ten seeds, \RA{with three visible-unit parameterizations, namely} Bernoulli units on min--max scaled \RA{data} and fixed-variance and learned-variance Gaussian units on standardized data. Aggregate MSE is not comparable across these \RA{(we compute the} Bernoulli model's MSE against binary \RA{samples,} and its data \RA{have} a different scale), so we compare held-out per-channel $R^2$ computed from the mean reconstruction. The Bernoulli model reaches a median $R^2$ of $0.09 \pm 0.03$, the fixed-variance Gaussian model $0.57 \pm 0.02$, and RTVarianceGaussianRBM $0.61 \pm 0.01$. The paired difference between the learned- and fixed-variance models is $+0.04$ (95\% CI $[+0.025, +0.056]$) in median $R^2$ and $-189$ in held-out MSE ($539 \pm 27$ versus $728 \pm 21$; CI $[-199, -177]$). With the learned variance, joint kinematics reconstruct well (median $R^2$ 0.86 for positions and 0.76 for velocities) and muscle activations moderately (0.56) (Figure~\ref{fig:mse_comparison}).
```

### 30. figure [h] center [width= ] fig1_training_mse_comparison.png center (a…

FIND:
```latex
\begin{figure}[h]
\begin{center}
\includegraphics[width=\linewidth]{fig1_training_mse_comparison.png}
\end{center}
\caption{
(a) Training MSE divided by total window variance (mean $\pm$ SD over ten seeds) for the fixed-variance Gaussian (red) and learned-variance Gaussian (green) RTRBMs; the dashed line marks epoch 15, when we unfreeze $\sigma$. Panel (a) omits the Bernoulli model because we measure its MSE against binary samples. (b) Median per-channel held-out $R^2$ for all three variants (bars: mean $\pm$ SD; dots: individual seeds).
}
\label{fig:mse_comparison}
\end{figure}
```

REPLACE WITH:
```latex
\begin{figure}[h]
\begin{center}
\includegraphics[width=\linewidth]{fig1_training_mse_comparison.png}
\end{center}
\caption{
(a) Training MSE divided by total window variance (mean $\pm$ SD over ten seeds) for the fixed-variance Gaussian (red) and learned-variance Gaussian (green) RTRBMs; the dashed line marks epoch 15, when \RA{we unfreeze} $\sigma$\RA{. Panel (a) omits the} Bernoulli model \RA{because we measure} its MSE against binary samples. (b) Median per-channel held-out $R^2$ for all three variants (bars: mean $\pm$ SD; dots: individual seeds).
}
\label{fig:mse_comparison}
\end{figure}
```

## RTDBN Embeddings and Movement Clustering

### 31. Applying the single-layer RTDBN ( n_h = 64 , k = 10 ) to embeddings fr…

FIND:
```latex
Applying the single-layer RTDBN ($n_h = 64$, $k = 10$) to embeddings from the frozen encoder gives 11{,}220 train+validation windows split across 10 populated clusters, with normalized entropy $0.978 \pm 0.007$ and a silhouette score of $0.154 \pm 0.013$ (ten seeds). The absolute silhouette is low, indicating overlapping rather than well-separated clusters, as expected for windows sampled along continuous trajectories. The clusters agree moderately with episode progress (NMI $0.265 \pm 0.013$) and reach distance ($0.353 \pm 0.029$), far above the chance level of at most $0.0025$, and a linear probe recovers episode progress from the embedding with $R^2 = 0.79 \pm 0.04$. The same $k$-means on the raw standardized windows does as well (NMI $0.263 \pm 0.005$ and $0.363 \pm 0.008$; canonical minus raw $+0.003$, 95\% CI over seeds $[-0.005,+0.010]$, and $-0.010$, $[-0.026,+0.006]$), and the window means, both PCA variants, both autoencoders and the $\mathbf{W}'=0$ model give similar values (Table~\ref{tab:cluster_baselines}, Appendix~\ref{app:clusterbase}). The RTRBM clusters are also less consistent across seeds (adjusted Rand index $0.63$, against $0.85$--$0.86$ for the raw windows and PCA).
```

REPLACE WITH:
```latex
Applying the single-layer RTDBN ($n_h = 64$, $k = 10$) to embeddings from the frozen encoder gives 11{,}220 train+validation windows split across 10 populated clusters, with normalized entropy $0.978 \pm 0.007$ and a silhouette score of $0.154 \pm 0.013$ (ten seeds). The absolute silhouette is low, indicating overlapping rather than well-separated clusters, as expected for windows sampled along continuous trajectories. \RB{The clusters agree moderately} with \RB{episode progress} (NMI $0.265 \pm 0.013$\RB{) and reach distance ($0.353 \pm 0.029$), far above the chance level of at most $0.0025$,} and a linear probe recovers \RB{episode progress} from the embedding with $R^2 = 0.79 \pm 0.04$. \RB{The same $k$-means on the raw standardized windows does as well (NMI $0.263 \pm 0.005$ and $0.363 \pm 0.008$; canonical minus raw $+0.003$, 95\% CI over seeds $[-0.005,+0.010]$, and $-0.010$, $[-0.026,+0.006]$), and the window means, both PCA variants, both autoencoders and the $\mathbf{W}'=0$ model give similar values (Table~\ref{tab:cluster_baselines}, Appendix~\ref{app:clusterbase}). The RTRBM clusters are also less consistent across seeds (adjusted Rand index $0.63$, against $0.85$--$0.86$ for the raw windows and PCA).}
```

### 32. Figure~ fig:pca shows a PCA projection of the embeddings, colored by c…

FIND:
```latex
Figure~\ref{fig:pca} shows a PCA projection of the embeddings, colored by cluster.
```

REPLACE WITH:
```latex
\RA{Figure~\ref{fig:pca} shows a} PCA projection of the embeddings, colored by \RA{cluster.}
```

### 33. Looking at representative windows from the three largest clusters (see…

FIND:
```latex
Looking at representative windows from the three largest clusters (seed 1) shows a kinematic reading organized around distance to the target and closing rate. The largest cluster (n = 2{,}174) is near the target (mean reach-error norm 0.143 m) but still closing it (falling by 0.077 m within the window, compared to a population mean reach-error norm of 0.358 m); the second (n = 1{,}370) is also near the target (0.151 m) and nearly static (falling by only 0.018 m, with the lowest mean muscle-activation norm of the three being 1.449); and the third (n = 1{,}344) is far from the target (0.597 m) and is closing slowly (0.066 m). (Figure~\ref{fig:cluster_examples}).
```

REPLACE WITH:
```latex
Looking at representative windows from the three largest clusters (seed 1) shows a kinematic reading organized around distance to the target and closing rate. The largest cluster (n = 2{,}174) is near the target (mean reach-error norm 0.143 m) but still closing it (falling by 0.077 m within the window, \RA{compared to} a population mean reach-error norm of 0.358 m); the second (n = 1{,}370) is also near the target (0.151 m) and nearly static (falling by only 0.018 m, with the lowest mean muscle-activation norm of the three \RA{being} 1.449); and the third (n = 1{,}344) is far from the target (0.597 m) and \RA{is} closing slowly (0.066 m). (Figure~\ref{fig:cluster_examples}).
```

### 34. Across all 10 clusters, the mean reach-error norm falls into three ban…

FIND:
```latex
Across all 10 clusters, the mean reach-error norm falls into three bands (about 0.14--0.23 m, 0.43--0.50 m, and 0.58--0.65 m) and the closing rate varies within each band; the two fastest-closing clusters (n = 877 and n = 700) fall by 0.167 m and 0.157 m and have the highest joint speed (0.090) and tip displacement (0.328) of all ten. A more in-depth breakdown is provided in the appendix (Figure~\ref{fig:cluster_supplement}, Table~\ref{tab:cluster_all10}). These readings are merely descriptive as they are for one seed, and cluster identities and sizes differ across seeds.
```

REPLACE WITH:
```latex
Across all 10 clusters, \RA{the} mean reach-error norm falls into three bands (about 0.14--0.23 m, 0.43--0.50 m, and 0.58--0.65 m) and the closing rate varies within each band; the two fastest-closing clusters (n = 877 and n = 700) fall by 0.167 m and 0.157 m and have the highest joint speed (0.090) and tip displacement (0.328) of all ten. A more in-depth breakdown is provided in the appendix (Figure~\ref{fig:cluster_supplement}, Table~\ref{tab:cluster_all10}). These readings are \RA{merely descriptive as} they are for one seed, and cluster identities and sizes differ across seeds.
```

## Test Split Generalization

### 35. We apply the trained encoder and k -means centroids from the training …

FIND:
```latex
We apply the trained encoder and $k$-means centroids from the training split to the 15 held-out test episodes (1{,}980 windows). With the same procedure on both sets, held-out reconstruction MSE is $539 \pm 27$ on the test episodes and $547 \pm 29$ on the validation episodes, which is consistent with no overfitting to the training episodes. All 10 clusters stay populated on the test windows, the normalized entropy is $0.952 \pm 0.031$, and the silhouette score is $0.170 \pm 0.018$ on the test windows versus $0.154 \pm 0.013$ on train+validation. This indicates that the clustering is stable under an episode-disjoint split within our simulation setting.
```

REPLACE WITH:
```latex
We apply the trained encoder and $k$-means centroids from the training split to the 15 held-out test \RA{episodes (1}{\RA{,}}\RA{980 windows). With} the same procedure on both sets, \RA{held-out reconstruction MSE} is $539 \pm 27$ on the test episodes and $547 \pm 29$ on the validation episodes, which is consistent with no overfitting to the training episodes. All 10 clusters stay populated on the test windows, the normalized entropy is $0.952 \pm 0.031$, and the silhouette score is $0.170 \pm 0.018$ on the test windows versus $0.154 \pm 0.013$ on train+validation. This indicates that the clustering is stable under an episode-disjoint split within our simulation setting.
```

## Determining if Recurrence Matters: A W'= 0 Ablation

### 36. The window-length and hidden-size ablation (Appendix~ app:ablation ) d…

FIND:
```latex
The window-length and hidden-size ablation (Appendix~\ref{app:ablation}) does not test the paper's central premise directly, whether the recurrent connection $\mathbf{W}'$ improves the representation. To test it, we retrain the canonical $T=20$, $n_h=64$ configuration with $\mathbf{W}'$ initialized to zero and frozen throughout training, which removes the hidden state's dependence on its own history and reduces the model to a per-frame Gaussian RBM with learned variance, mean-pooled over the window as before.
```

REPLACE WITH:
```latex
The \RA{window-length} and \RA{hidden-size ablation (Appendix~\ref{app:ablation}) does} not test the paper's central premise \RA{directly, whether} the recurrent connection $\mathbf{W}'$ \RA{improves} the \RA{representation.} To \RA{test it,} we retrain the canonical $T=20$, $n_h=64$ configuration with $\mathbf{W}'$ initialized to zero and frozen throughout training, which removes the hidden state's dependence on its own history and reduces the model to a per-frame Gaussian RBM with learned variance, mean-pooled over the window as before.
```

### 37. With the ten splits as the unit of analysis, no metric in the first tw…

FIND:
```latex
With the ten splits as the unit of analysis, no metric in the first two rows of Table~\ref{tab:multiplier} differs between the two models. The paired difference in test MSE ($\mathbf{W}'=0$ minus canonical) is $-1.2$ (95\% bootstrap CI $[-19.0, +14.6]$, paired $t$ $p = 0.90$), in median $R^2$ $+0.006$ (CI $[-0.005, +0.017]$), and in test silhouette $+0.004$, and no probe difference has a confidence interval excluding zero (joint speed $+0.034$, CI $[-0.005, +0.087]$). Because the CIs are narrow, we can exclude a benefit of $\mathbf{W}'$ larger than 14.6 units of test MSE (2.7\%) or 0.005 in median $R^2$ at this sample size. When we resample episodes (\S\ref{sec:inference}), the episode-progress and reach-trend differences remain indistinguishable from zero (canonical minus $\mathbf{W}'=0$, $+0.008$, 95\% CI $[-0.005,+0.021]$, and $-0.011$, $[-0.036,+0.013]$), but the canonical model is lower on joint speed ($-0.034$, $[-0.065,-0.008]$; Holm $p=0.03$ over the three probes). The result therefore shows no benefit from $\mathbf{W}'$, and a small cost on joint speed.
```

REPLACE WITH:
```latex
\RA{With} the \RA{ten splits as the unit} of \RA{analysis, no} metric in \RA{the first two rows of} Table~\RA{\ref{tab:multiplier}} differs between the two \RA{models. The} paired difference in test MSE ($\mathbf{W}'=0$ minus canonical) is $-1.2$ (95\% bootstrap CI $[-19.0, +14.6]$, paired $t$ $p = 0.90$), in median $R^2$ $+0.006$ (CI $[-0.005, +0.017]$), and in test silhouette $+0.004$\RA{, and} no probe difference has a confidence interval excluding zero (joint \RA{speed} $+0.034$, CI $[-0.005, +0.087]$). Because the CIs are narrow, \RA{we can exclude} a benefit of $\mathbf{W}'$ larger than \RC{14.6} units of test MSE \RC{(2.7}\%) or 0.005 in median $R^2$ at this sample size. \RA{When we resample episodes (\S\ref{sec:inference}), the} \RB{episode-progress} \RA{and reach-trend differences remain indistinguishable from zero (canonical minus $\mathbf{W}'=0$, $+0.008$, 95\% CI $[-0.005,+0.021]$, and $-0.011$, $[-0.036,+0.013]$), but the canonical model is lower on joint speed ($-0.034$, $[-0.065,-0.008]$; Holm $p=0.03$ over the three probes). The result therefore shows no benefit from $\mathbf{W}'$, and a small cost on joint speed.}
```

## Does the Result Depend on the Learning Rate of W'?

### 38. The canonical reach model trains W ' and h _0 with a learning rate 0.0…

FIND:
```latex
The canonical reach model trains $\mathbf{W}'$ and $\mathbf{h}_0$ with a learning rate 0.01 times that of the other weights (\S\ref{sec:training}), which could hide a benefit of recurrence. We therefore repeat the comparison with multipliers of 0.1 and 1 (ten splits each, everything else unchanged; Table~\ref{tab:multiplier}) and correct the nine multiplier-by-probe contrasts against $\mathbf{W}'=0$ with Holm's method (episodes resampled). After correction, the $0.1\times$ model improves only joint speed ($+0.029$, 95\% CI $[+0.010,+0.054]$, Holm $p=0.03$), and the $1\times$ model improves no probe (its largest gain, reach trend $+0.032$, has Holm $p=0.24$) while raising the test MSE from $538$ to $724$. No probe meets the criterion we set before running these experiments, that the $1\times$ model beat $\mathbf{W}'=0$ with Holm $p<0.05$ where the $0.01\times$ model does not. Increasing the recurrent learning rate therefore did not produce consistent benefits across reach outcomes. An intermediate multiplier improved joint-speed decoding, episode-progress and reach-trend improvements were not consistently supported, and the largest multiplier worsened reconstruction. The multiplier also sets how much the hidden units use the recurrence. On the test windows, the median ratio of the recurrent to the data input to the hidden units, $\lVert\mathbf{W}'\hat{\mathbf{h}}_{t-1}\rVert/\lVert\mathbf{W}^{\top}(\mathbf{v}_t/\boldsymbol{\sigma}^2)\rVert$, is $0.017$, $0.15$ and $0.67$ for the $0.01\times$, $0.1\times$ and $1\times$ reach models, $0.040$ to $0.069$ for the canonical gait models and $1.02$ to $1.13$ for the $1\times$ gait models (Table~\ref{tab:wprime}, Appendix~\ref{app:clusterbase}), so the canonical models make little use of $\mathbf{W}'$. On the gait data, the cohort-1 gain over $\mathbf{W}'=0$ appears with both multipliers we ran there, $0.01\times$ and $1\times$ (random-forest differences $+0.025$, 95\% CI $[+0.006,+0.044]$, for $0.01\times$ and $+0.061$, $[+0.033,+0.089]$, for $1\times$; Holm $p=0.014$ and $4\times10^{-4}$ over four contrasts), and in cohort~2 no multiplier in $\{0.01, 0.1, 1\}$ improves on $\mathbf{W}'=0$ (random-forest differences $+0.001$, $-0.015$ and $+0.004$; Holm $p=1$ over six contrasts).
```

REPLACE WITH:
```latex
\RA{The canonical reach model trains $\mathbf{W}'$ and $\mathbf{h}_0$ with a learning rate 0.01 times that of the other weights (\S\ref{sec:training}), which could hide a benefit of recurrence. We therefore repeat the comparison with multipliers of 0.1 and 1 (ten splits each, everything else unchanged; Table~\ref{tab:multiplier}) and correct the nine multiplier-by-probe contrasts against $\mathbf{W}'=0$ with Holm's method (episodes resampled). After correction, the $0.1\times$ model improves only joint speed ($+0.029$, 95\% CI $[+0.010,+0.054]$, Holm $p=0.03$), and the $1\times$ model improves no probe (its largest gain, reach trend $+0.032$, has Holm $p=0.24$) while raising the test MSE from $538$ to $724$. No probe meets the criterion we set before running these experiments, that the $1\times$ model beat $\mathbf{W}'=0$ with Holm $p<0.05$ where the $0.01\times$ model does not. Increasing the recurrent learning rate therefore did not produce consistent benefits across reach outcomes. An intermediate multiplier improved joint-speed decoding,} \RB{episode-progress} \RA{and reach-trend improvements were not consistently supported, and the largest multiplier worsened reconstruction.} \RB{The multiplier also sets how much the hidden units use the recurrence. On the test windows, the median ratio of the recurrent to the data input to the hidden units, $\lVert\mathbf{W}'\hat{\mathbf{h}}_{t-1}\rVert/\lVert\mathbf{W}^{\top}(\mathbf{v}_t/\boldsymbol{\sigma}^2)\rVert$, is $0.017$, $0.15$ and $0.67$ for the $0.01\times$, $0.1\times$ and $1\times$ reach models, $0.040$ to $0.069$ for the canonical gait models and $1.02$ to $1.13$ for the $1\times$ gait models (Table~\ref{tab:wprime}, Appendix~\ref{app:clusterbase}), so the canonical models make little use of $\mathbf{W}'$.} \RA{On the gait data, the cohort-1 gain over $\mathbf{W}'=0$ appears with both multipliers we ran there, $0.01\times$ and $1\times$ (random-forest differences $+0.025$, 95\% CI $[+0.006,+0.044]$, for $0.01\times$ and $+0.061$, $[+0.033,+0.089]$, for $1\times$; Holm $p=0.014$ and $4\times10^{-4}$ over four contrasts), and in cohort~2 no multiplier in $\{0.01, 0.1, 1\}$ improves on $\mathbf{W}'=0$ (random-forest differences $+0.001$, $-0.015$ and $+0.004$; Holm $p=1$ over six contrasts).}
```

### 39. table [t] Reach results as a function of the learning-rate multiplier …

FIND:
```latex
\begin{table}[t]
\caption{Reach results as a function of the learning-rate multiplier of $\mathbf{W}'$ (base learning rate 1.0, ten splits, mean $\pm$ SD; identical data, splits and schedule). The canonical model uses $\times0.01$; $\mathbf{W}'=0$ removes the recurrence. Probe columns are test $R^2$ of a ridge probe on the embedding; Progress is the window's relative position in its episode.}
\label{tab:multiplier}
\begin{center}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & Test MSE & Median $R^2$ & Test silhouette & Progress & Reach trend & Joint speed \\
\midrule
$\mathbf{W}'=0$ & $538 \pm 31$ & $0.615 \pm 0.018$ & $0.174 \pm 0.018$ & $0.779 \pm 0.054$ & $0.376 \pm 0.043$ & $0.825 \pm 0.057$ \\
$\mathbf{W}'$ ($\times0.01$, canonical) & $539 \pm 27$ & $0.608 \pm 0.012$ & $0.170 \pm 0.018$ & $0.786 \pm 0.044$ & $0.365 \pm 0.037$ & $0.790 \pm 0.088$ \\
$\mathbf{W}'$ ($\times0.1$) & $563 \pm 34$ & $0.637 \pm 0.017$ & $0.166 \pm 0.014$ & $0.795 \pm 0.043$ & $0.382 \pm 0.038$ & $0.854 \pm 0.032$ \\
$\mathbf{W}'$ ($\times1$) & $724 \pm 67$ & $0.582 \pm 0.034$ & $0.174 \pm 0.013$ & $0.785 \pm 0.057$ & $0.408 \pm 0.058$ & $0.838 \pm 0.040$ \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[t]
\caption{\RA{Reach results as a function of the learning-rate multiplier of $\mathbf{W}'$ (base learning rate 1.0, ten splits, mean $\pm$ SD; identical data, splits and schedule). The canonical model uses $\times0.01$; $\mathbf{W}'=0$ removes the recurrence. Probe columns are test $R^2$ of a ridge probe on the} \RB{embedding; Progress is the window's relative position in its episode.}}
\label{tab:multiplier}
\begin{center}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \RA{Test MSE} & \RA{Median $R^2$} & \RA{Test silhouette} & \RB{Progress} & \RA{Reach trend} & \RA{Joint speed} \\
\midrule
\RA{$\mathbf{W}'=0$} & \RA{$538 \pm 31$} & \RA{$0.615 \pm 0.018$} & \RA{$0.174 \pm 0.018$} & \RA{$0.779 \pm 0.054$} & \RA{$0.376 \pm 0.043$} & \RA{$0.825 \pm 0.057$} \\
\RA{$\mathbf{W}'$ ($\times0.01$, canonical)} & \RA{$539 \pm 27$} & \RA{$0.608 \pm 0.012$} & \RA{$0.170 \pm 0.018$} & \RA{$0.786 \pm 0.044$} & \RA{$0.365 \pm 0.037$} & \RA{$0.790 \pm 0.088$} \\
\RA{$\mathbf{W}'$ ($\times0.1$)} & \RA{$563 \pm 34$} & \RA{$0.637 \pm 0.017$} & \RA{$0.166 \pm 0.014$} & \RA{$0.795 \pm 0.043$} & \RA{$0.382 \pm 0.038$} & \RA{$0.854 \pm 0.032$} \\
\RA{$\mathbf{W}'$ ($\times1$)} & \RA{$724 \pm 67$} & \RA{$0.582 \pm 0.034$} & \RA{$0.174 \pm 0.013$} & \RA{$0.785 \pm 0.057$} & \RA{$0.408 \pm 0.058$} & \RA{$0.838 \pm 0.040$} \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

## Temporal-Order Diagnostic

### 40. To test directly whether the embeddings use the order of the frames, w…

FIND:
```latex
To test directly whether the embeddings use the order of the frames, we permute the frames within every test window (an independent random permutation per window; the same permutations for all encoders), recompute the embedding with the frozen encoder, and score the probe fitted on the original training embeddings. We confirm that an encoder without recurrence and with a permutation-invariant window summary (a time mean or per-channel statistics) cannot see the shuffle by construction. The embeddings of the $\mathbf{W}'=0$ model, the MLP autoencoder, frame-wise PCA and the summary statistics change by less than $10^{-6}$ in relative norm (float32 round-off), and their accuracy does not change. Table~\ref{tab:shuffle_gait} gives the other gait encoders.
```

REPLACE WITH:
```latex
\RA{To test directly whether the embeddings use the order of the frames, we permute the frames within every test window (an independent random permutation per window; the same permutations for all encoders), recompute the embedding with the frozen encoder, and score the probe fitted on the original training embeddings. We confirm that an encoder without recurrence and with a permutation-invariant window summary (a time mean or per-channel statistics) cannot see the shuffle by construction. The embeddings of the $\mathbf{W}'=0$ model, the MLP autoencoder, frame-wise PCA and the summary statistics change by less than $10^{-6}$ in relative norm (float32 round-off), and their accuracy does not change. Table~\ref{tab:shuffle_gait} gives the other gait encoders.}
```

### 41. On the reach data the canonical ( 0.01 ) model is nearly order-blind (…

FIND:
```latex
On the reach data the canonical ($0.01\times$) model is nearly order-blind (relative change of the embedding $0.5\%$, probe $R^2$ unchanged to three decimals), whereas the $1\times$ model uses order moderately (relative change $13.5\%$; $R^2$ falls by $0.012$ for episode progress, $0.024$ for reach trend and $0.007$ for speed, Holm $p\le0.04$ over six tests) and window PCA depends strongly on it (reach-trend $R^2$ falls from $0.660$ to $0.341$). On the gait data (Table~\ref{tab:shuffle_gait}) the canonical models are order-blind in both cohorts, and in cohort~1 the accuracy of the $1\times$ model does not change either, so the cohort-1 gains of both models over $\mathbf{W}'=0$ survive destroying the frame order. In cohort~2 the $1\times$ model does depend on order (Holm $p\le0.006$ for both probes), but this dependence brings no gain over $\mathbf{W}'=0$ (Table~\ref{tab:gait}); refitting the probe on shuffled training windows recovers part of the loss (random forest $0.584$).
```

REPLACE WITH:
```latex
\RA{On the reach data the canonical ($0.01\times$) model is nearly order-blind (relative change of the embedding $0.5\%$, probe $R^2$ unchanged to three decimals), whereas the $1\times$ model uses order moderately (relative change $13.5\%$; $R^2$ falls by $0.012$ for} \RB{episode progress,} \RA{$0.024$ for reach trend and $0.007$ for speed, Holm $p\le0.04$ over six tests) and window PCA depends strongly on it (reach-trend $R^2$ falls from $0.660$ to $0.341$). On the gait data (Table~\ref{tab:shuffle_gait}) the canonical models are order-blind in both} \RB{cohorts, and in} \RA{cohort~1 the accuracy of the $1\times$ model does not change either, so} \RB{the cohort-1 gains of both models} \RA{over $\mathbf{W}'=0$} \RB{survive} \RA{destroying the frame order. In cohort~2 the $1\times$ model does depend on order (Holm $p\le0.006$ for both probes), but this dependence brings no gain over $\mathbf{W}'=0$ (Table~\ref{tab:gait}); refitting the probe on shuffled training windows recovers part of the loss (random forest $0.584$).}
```

### 42. These encoders saw ordered windows during training, so a test-time shu…

FIND:
```latex
These encoders saw ordered windows during training, so a test-time shuffle cannot rule out that $\mathbf{W}'$ learned from frame order. We therefore retrained the cohort-1 $1\times$ model with the frames of every training window permuted (a fixed, independent permutation per window; all other windows in their original order; same splits, schedule and learning rate), and fixed the comparison and a Holm-corrected threshold before running it. The shuffle-trained model reaches $0.559$ (random forest) and $0.494$ (linear), between the ordered-trained model ($0.577$, $0.514$) and $\mathbf{W}'=0$ ($0.515$, $0.470$). Ordered minus shuffle-trained is $+0.025$ (subject-level 95\% CI $[+0.003,+0.047]$) with the random forest and $+0.024$ ($[-0.000,+0.046]$) with the linear probe, Holm $p=0.064$ for both, so the effect misses the threshold, and the shuffle-trained model stays above $\mathbf{W}'=0$ ($+0.036$, $[+0.006,+0.065]$, random forest). Training on shuffled windows therefore reduced the estimated recurrence advantage, but the ordered-versus-shuffled difference did not survive multiple-comparison correction. A substantial advantage remained after shuffled training, so the current evidence does not establish that the gain primarily reflects temporal-order modeling.
```

REPLACE WITH:
```latex
\RA{These encoders saw ordered windows during training, so a test-time shuffle cannot rule out that $\mathbf{W}'$ learned from frame order. We therefore retrained the cohort-1 $1\times$ model with the frames of every training window permuted (a fixed, independent permutation per window; all other windows in their original order; same splits, schedule and learning rate), and fixed the comparison and a Holm-corrected threshold before running it. The shuffle-trained model reaches $0.559$ (random forest) and $0.494$ (linear), between the ordered-trained model ($0.577$, $0.514$) and $\mathbf{W}'=0$ ($0.515$, $0.470$). Ordered minus shuffle-trained is $+0.025$ (subject-level 95\% CI $[+0.003,+0.047]$) with the random forest and $+0.024$ ($[-0.000,+0.046]$) with the linear probe, Holm $p=0.064$ for both, so the effect misses the threshold, and the shuffle-trained model stays above $\mathbf{W}'=0$ ($+0.036$, $[+0.006,+0.065]$, random forest). Training on shuffled windows therefore reduced the estimated recurrence advantage, but the ordered-versus-shuffled difference did not survive multiple-comparison correction. A substantial advantage remained after shuffled training, so the current evidence does not establish that the gain primarily reflects temporal-order modeling.}
```

### 43. With the canonical model, the same pre-specified test also misses the …

FIND:
```latex
With the canonical model, the same pre-specified test also misses the threshold. Its shuffle-trained version reaches $0.524$ (random forest) and $0.481$ (linear), between the ordered-trained model ($0.542$, $0.496$) and $\mathbf{W}'=0$ ($0.515$, $0.470$). Ordered minus shuffle-trained is $+0.018$ ($[+0.001,+0.034]$) and $+0.027$ ($[+0.003,+0.050]$), Holm $p=0.075$ for both, and the shuffle-trained model is indistinguishable from $\mathbf{W}'=0$ ($+0.008$ for both probes, with intervals that include zero). Shuffled training removes 69\% and 77\% of the canonical model's small gain in point estimate, but because neither difference is significant, this test cannot tell whether the gain comes from frame order.
```

REPLACE WITH:
```latex
\RB{With the canonical model, the same pre-specified test also misses the threshold. Its shuffle-trained version reaches $0.524$ (random forest) and $0.481$ (linear), between the ordered-trained model ($0.542$, $0.496$) and $\mathbf{W}'=0$ ($0.515$, $0.470$). Ordered minus shuffle-trained is $+0.018$ ($[+0.001,+0.034]$) and $+0.027$ ($[+0.003,+0.050]$), Holm $p=0.075$ for both, and the shuffle-trained model is indistinguishable from $\mathbf{W}'=0$ ($+0.008$ for both probes, with intervals that include zero). Shuffled training removes 69\% and 77\% of the canonical model's small gain in point estimate, but because neither difference is significant, this test cannot tell whether the gain comes from frame order.}
```

### 44. table [t] Frame-shuffle diagnostic, gait (T=30; ten splits). Relative …

FIND:
```latex
\begin{table}[t]
\caption{Frame-shuffle diagnostic, gait (T=30; ten splits). Relative change of the test embedding ($\lVert e_{\text{shuf}}-e\rVert/\lVert e\rVert$), accuracy on original $\to$ shuffled test windows with the probe fitted on the original training embeddings, and the subject-level change with 95\% CI. The table omits the order-invariant encoders (MLP-AE, frame-wise PCA, summary statistics), which change by less than $10^{-6}$ like $\mathbf{W}'=0$. We refit the PCA models from the training windows, so their unshuffled accuracy can differ by up to 0.003 from Table~\ref{tab:gait}.}
\label{tab:shuffle_gait}
\begin{center}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
 & Encoder & Rel. change & Linear & $\Delta$ [95\% CI] & Random forest & $\Delta$ [95\% CI] \\
\midrule
Cohort 1 & RTRBM ($\mathbf{W}'$ $\times1$) & 0.043 & 0.514$\to$0.511 & $-0.000$ [$-0.005$, $+0.005$] & 0.577$\to$0.573 & $+0.001$ [$-0.009$, $+0.010$] \\
Cohort 1 & RTRBM ($\mathbf{W}'$ $\times0.01$) & 0.002 & 0.496$\to$0.496 & $+0.000$ [$-0.000$, $+0.001$] & 0.542$\to$0.542 & $+0.000$ [$-0.002$, $+0.002$] \\
Cohort 1 & RTRBM $\mathbf{W}'=0$ & $<10^{-6}$ & 0.470$\to$0.470 & $+0.000$ & 0.515$\to$0.515 & $-0.000$ \\
Cohort 1 & GRU-AE & 0.070 & 0.497$\to$0.496 & $-0.001$ [$-0.009$, $+0.008$] & 0.466$\to$0.464 & $-0.002$ [$-0.006$, $+0.001$] \\
Cohort 1 & PCA window & 0.426 & 0.465$\to$0.471 & $+0.006$ [$+0.002$, $+0.011$] & 0.512$\to$0.463 & $-0.041$ [$-0.062$, $-0.020$] \\
\midrule
Cohort 2 & RTRBM ($\mathbf{W}'$ $\times1$) & 0.199 & 0.529$\to$0.465 & $-0.060$ [$-0.096$, $-0.030$] & 0.610$\to$0.511 & $-0.087$ [$-0.120$, $-0.056$] \\
Cohort 2 & RTRBM ($\mathbf{W}'$ $\times0.01$) & 0.016 & 0.554$\to$0.550 & $-0.004$ [$-0.009$, $+0.000$] & 0.602$\to$0.600 & $-0.002$ [$-0.006$, $+0.002$] \\
Cohort 2 & RTRBM $\mathbf{W}'=0$ & $<10^{-6}$ & 0.517$\to$0.517 & $+0.000$ & 0.591$\to$0.591 & $+0.000$ \\
Cohort 2 & GRU-AE & 0.062 & 0.499$\to$0.436 & $-0.066$ [$-0.117$, $-0.017$] & 0.479$\to$0.478 & $-0.001$ [$-0.004$, $+0.003$] \\
Cohort 2 & PCA window & 0.674 & 0.455$\to$0.429 & $-0.024$ [$-0.048$, $+0.000$] & 0.559$\to$0.411 & $-0.142$ [$-0.175$, $-0.107$] \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[t]
\caption{\RA{Frame-shuffle diagnostic, gait (T=30; ten splits). Relative change of the test embedding ($\lVert e_{\text{shuf}}-e\rVert/\lVert e\rVert$), accuracy on original $\to$ shuffled test windows with the probe fitted on the original training embeddings, and the subject-level change with 95\% CI. The table omits the order-invariant encoders (MLP-AE, frame-wise PCA, summary statistics), which change by less than $10^{-6}$ like $\mathbf{W}'=0$. We refit the PCA models from the training windows, so their unshuffled accuracy can differ by up to 0.003 from Table~\ref{tab:gait}.}}
\label{tab:shuffle_gait}
\begin{center}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
 & \RA{Encoder} & \RA{Rel. change} & \RA{Linear} & \RA{$\Delta$ [95\% CI]} & \RA{Random forest} & \RA{$\Delta$ [95\% CI]} \\
\midrule
\RA{Cohort 1} & \RA{RTRBM ($\mathbf{W}'$ $\times1$)} & \RA{0.043} & \RA{0.514$\to$0.511} & \RA{$-0.000$ [$-0.005$, $+0.005$]} & \RA{0.577$\to$0.573} & \RA{$+0.001$ [$-0.009$, $+0.010$]} \\
\RA{Cohort 1} & \RA{RTRBM ($\mathbf{W}'$ $\times0.01$)} & \RA{0.002} & \RA{0.496$\to$0.496} & \RA{$+0.000$ [$-0.000$, $+0.001$]} & \RA{0.542$\to$0.542} & \RA{$+0.000$ [$-0.002$, $+0.002$]} \\
\RA{Cohort 1} & \RA{RTRBM $\mathbf{W}'=0$} & \RA{$<10^{-6}$} & \RA{0.470$\to$0.470} & \RA{$+0.000$} & \RA{0.515$\to$0.515} & \RA{$-0.000$} \\
\RA{Cohort 1} & \RA{GRU-AE} & \RA{0.070} & \RA{0.497$\to$0.496} & \RA{$-0.001$ [$-0.009$, $+0.008$]} & \RA{0.466$\to$0.464} & \RA{$-0.002$ [$-0.006$, $+0.001$]} \\
\RA{Cohort 1} & \RA{PCA window} & \RA{0.426} & \RA{0.465$\to$0.471} & \RA{$+0.006$ [$+0.002$, $+0.011$]} & \RA{0.512$\to$0.463} & \RA{$-0.041$ [$-0.062$, $-0.020$]} \\
\midrule
\RA{Cohort 2} & \RA{RTRBM ($\mathbf{W}'$ $\times1$)} & \RA{0.199} & \RA{0.529$\to$0.465} & \RA{$-0.060$ [$-0.096$, $-0.030$]} & \RA{0.610$\to$0.511} & \RA{$-0.087$ [$-0.120$, $-0.056$]} \\
\RA{Cohort 2} & \RA{RTRBM ($\mathbf{W}'$ $\times0.01$)} & \RA{0.016} & \RA{0.554$\to$0.550} & \RA{$-0.004$ [$-0.009$, $+0.000$]} & \RA{0.602$\to$0.600} & \RA{$-0.002$ [$-0.006$, $+0.002$]} \\
\RA{Cohort 2} & \RA{RTRBM $\mathbf{W}'=0$} & \RA{$<10^{-6}$} & \RA{0.517$\to$0.517} & \RA{$+0.000$} & \RA{0.591$\to$0.591} & \RA{$+0.000$} \\
\RA{Cohort 2} & \RA{GRU-AE} & \RA{0.062} & \RA{0.499$\to$0.436} & \RA{$-0.066$ [$-0.117$, $-0.017$]} & \RA{0.479$\to$0.478} & \RA{$-0.001$ [$-0.004$, $+0.003$]} \\
\RA{Cohort 2} & \RA{PCA window} & \RA{0.674} & \RA{0.455$\to$0.429} & \RA{$-0.024$ [$-0.048$, $+0.000$]} & \RA{0.559$\to$0.411} & \RA{$-0.142$ [$-0.175$, $-0.107$]} \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

## Number of Clusters

### 45. We sweep k 2, , 20 to check that k = 10 holds up (Figure~ fig:cluster_…

FIND:
```latex
We sweep $k \in \{2, \ldots, 20\}$ to check that $k = 10$ holds up (Figure~\ref{fig:cluster_analysis}, seed 1). Silhouette falls from 0.247 at $k = 2$ to 0.142 at $k = 20$ and is roughly flat at 0.14--0.16 for $k \geq 7$, as expected when clusters are only weakly separated \citep{teng2025silhouette}, and the within-cluster sum of squares falls from 33{,}148 to 17{,}546 with no sharp elbow. Neither curve singles out any $k$, including $k = 10$ (silhouette 0.157), so we keep it throughout.
```

REPLACE WITH:
```latex
We sweep $k \in \{2, \ldots, 20\}$ to \RA{check} that $k = 10$ holds up (Figure~\ref{fig:cluster_analysis}\RA{, seed 1).} Silhouette \RA{falls} from 0.247 at $k = 2$ to 0.142 at $k = 20$ and is roughly flat at 0.14--0.16 for $k \geq 7$\RA{, as} expected when clusters are only weakly \RA{separated \citep{teng2025silhouette}, and} the within-cluster sum of squares \RA{falls} from 33{,}148 to 17{,}546 with no sharp \RA{elbow. Neither curve singles out} any \RA{$k$, including} $k = 10$ (silhouette \RA{0.157), so we keep} it \RA{throughout.}
```

## Comparison with Non-RBM Baselines

### 46. We compare the RTRBM with plain non-probabilistic models on the same t…

FIND:
```latex
We compare the RTRBM with plain non-probabilistic models on the same ten splits, scaling, windows, $k$-means, and probes, namely PCA on the flattened window or frame by frame, a frame-wise autoencoder, and a causal GRU autoencoder that reconstructs each frame from the recurrent state after seeing it (the closest non-probabilistic analogue of the RTRBM). All use 64-dimensional embeddings, the same 30 training epochs, and a learning rate from $\{10^{-3}, 3 \times 10^{-3}\}$ chosen on validation reconstruction error on one seed (Table~\ref{tab:baselines}).
```

REPLACE WITH:
```latex
We \RA{compare} the RTRBM with plain non-probabilistic models on the same ten splits, scaling, windows, $k$-means, and \RA{probes, namely} PCA on the flattened window or frame by frame, a frame-wise autoencoder, and a causal GRU autoencoder \RA{that reconstructs} each frame from the recurrent state after seeing it (the closest non-probabilistic analogue of the RTRBM). All use 64-dimensional embeddings, the same 30 training epochs, and a learning rate from $\{10^{-3}, 3 \times 10^{-3}\}$ chosen on validation reconstruction error on one seed (Table~\ref{tab:baselines}).
```

### 47. table [t] RTRBM variants and non-RBM baselines on the held-out reach w…

FIND:
```latex
\begin{table}[t]
\caption{RTRBM variants and non-RBM baselines on the held-out reach windows (ten seeds, mean $\pm$ s.d.). MSE is summed over the 20 frames and 80 channels of a window and averaged over windows (the RBM numbers use sampled binary hidden states; the baselines are deterministic). Silhouette is computed on the train and validation episodes ($k=10$). Probe columns are held-out $R^2$ of a ridge probe on the embedding; Progress is the window's relative position in its episode.}
\label{tab:baselines}
\centering
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Model & Test MSE & Median $R^2$ & Silhouette & Progress & Speed & Reach trend \\
\midrule
RTRBM, canonical & $539.5 \pm 26.8$ & $0.608 \pm 0.012$ & $0.154 \pm 0.013$ & $0.786 \pm 0.044$ & $0.790 \pm 0.088$ & $0.365 \pm 0.037$ \\
RTRBM, $\mathbf{W}'=0$ & $538.2 \pm 31.2$ & $0.615 \pm 0.018$ & $0.149 \pm 0.010$ & $0.779 \pm 0.054$ & $0.825 \pm 0.057$ & $0.376 \pm 0.043$ \\
\midrule
PCA, flattened windows & $478.8 \pm 14.4$ & $0.714 \pm 0.020$ & $0.088 \pm 0.002$ & $0.808 \pm 0.030$ & $0.329 \pm 0.079$ & $0.660 \pm 0.033$ \\
PCA, frame-wise & $0.0 \pm 0.0$ & $1.000 \pm 0.000$ & $0.098 \pm 0.003$ & $0.805 \pm 0.033$ & $0.345 \pm 0.069$ & $0.540 \pm 0.047$ \\
Frame-wise autoencoder & $2.3 \pm 0.5$ & $0.998 \pm 0.000$ & $0.077 \pm 0.007$ & $0.803 \pm 0.032$ & $0.327 \pm 0.081$ & $0.531 \pm 0.049$ \\
Causal GRU autoencoder & $2.0 \pm 0.4$ & $0.999 \pm 0.000$ & $0.080 \pm 0.008$ & $0.801 \pm 0.032$ & $0.326 \pm 0.081$ & $0.531 \pm 0.056$ \\
\bottomrule
\end{tabular}}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[t]
\caption{RTRBM variants and non-RBM baselines on the held-out reach windows (ten seeds, mean $\pm$ s.d.). MSE is summed over the 20 frames and 80 channels of a window and averaged over windows (the RBM numbers use sampled binary hidden states; the baselines are deterministic). Silhouette is computed on the train and validation episodes ($k=10$). Probe columns are held-out $R^2$ of a ridge probe on the \RB{embedding; Progress is the window's relative position in its episode.}}
\label{tab:baselines}
\centering
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Model & Test MSE & Median $R^2$ & Silhouette & \RB{Progress} & Speed & Reach trend \\
\midrule
RTRBM, canonical & $539.5 \pm 26.8$ & $0.608 \pm 0.012$ & $0.154 \pm 0.013$ & $0.786 \pm 0.044$ & $0.790 \pm 0.088$ & $0.365 \pm 0.037$ \\
RTRBM, $\mathbf{W}'=0$ & $538.2 \pm 31.2$ & $0.615 \pm 0.018$ & $0.149 \pm 0.010$ & $0.779 \pm 0.054$ & $0.825 \pm 0.057$ & $0.376 \pm 0.043$ \\
\midrule
PCA, flattened windows & $478.8 \pm 14.4$ & $0.714 \pm 0.020$ & $0.088 \pm 0.002$ & $0.808 \pm 0.030$ & $0.329 \pm 0.079$ & $0.660 \pm 0.033$ \\
PCA, frame-wise & $0.0 \pm 0.0$ & $1.000 \pm 0.000$ & $0.098 \pm 0.003$ & $0.805 \pm 0.033$ & $0.345 \pm 0.069$ & $0.540 \pm 0.047$ \\
Frame-wise autoencoder & $2.3 \pm 0.5$ & $0.998 \pm 0.000$ & $0.077 \pm 0.007$ & $0.803 \pm 0.032$ & $0.327 \pm 0.081$ & $0.531 \pm 0.049$ \\
Causal GRU autoencoder & $2.0 \pm 0.4$ & $0.999 \pm 0.000$ & $0.080 \pm 0.008$ & $0.801 \pm 0.032$ & $0.326 \pm 0.081$ & $0.531 \pm 0.056$ \\
\bottomrule
\end{tabular}}
\end{table}
```

### 48. The RTRBM variants are not competitive reconstructors. Frame-wise PCA …

FIND:
```latex
The RTRBM variants are not competitive reconstructors. Frame-wise PCA with 64 components reconstructs the held-out windows essentially exactly (median $R^2$ 1.000), because the 80 channels are highly redundant, and the autoencoders reach median $R^2$ of at least 0.998, against 0.608 for the canonical RTRBM and 0.615 for the $\mathbf{W}'=0$ variant. The baselines are better on the probes for the reach quantities (0.66 for windowed PCA against 0.37 for the canonical RTRBM on reach trend; paired differences are positive for every baseline, Holm-adjusted $p < 0.001$). The RTRBM embeddings are better on the speed probe (mean absolute joint velocity, 0.79 against at most 0.35 for every baseline in Table~\ref{tab:baselines}). The $\mathbf{W}'=0$ model has the same speed probe (0.82), so recurrence does not explain this. Resampling episodes (\S\ref{sec:inference}) gives the same conclusions (reach trend $-0.17$ to $-0.30$ and joint speed $+0.45$ to $+0.47$, Holm $p\le0.0012$ for both; episode progress $-0.014$ to $-0.022$, Holm $p=0.38$).
```

REPLACE WITH:
```latex
The RTRBM variants are not competitive reconstructors. Frame-wise PCA with 64 components reconstructs the held-out windows essentially exactly (median $R^2$ 1.000), because the 80 channels are highly redundant, and the autoencoders reach median $R^2$ of at least 0.998, against 0.608 for the canonical RTRBM and 0.615 for the $\mathbf{W}'=0$ variant. The baselines are better on the probes for the reach quantities \RA{(0.66} for windowed PCA against 0.37 for the canonical \RA{RTRBM on reach trend;} paired differences are positive for every baseline, Holm-adjusted $p < 0.001$). The RTRBM embeddings are better on the speed probe (mean absolute joint \RA{velocity,} 0.79 against at most 0.35 for every baseline in Table~\ref{tab:baselines}). The $\mathbf{W}'=0$ model has the same speed probe (0.82), so \RA{recurrence does} not \RA{explain this. Resampling episodes (\S\ref{sec:inference}) gives the same conclusions (reach trend $-0.17$} to \RA{$-0.30$ and joint speed $+0.45$ to $+0.47$, Holm $p\le0.0012$ for both;} \RB{episode progress} \RA{$-0.014$ to $-0.022$, Holm $p=0.38$).}
```

## Walking-Speed Classification on Two Gait Cohorts

### 49. Table~ tab:gait gives the held-out-subject accuracies of the two probe…

FIND:
```latex
Table~\ref{tab:gait} gives the held-out-subject accuracies of the two probes for the canonical RTRBM and the secondary $1\times$ model. Accuracy varies widely between subjects (SD 0.10--0.18; Table~\ref{tab:subject_acc}), and averaged over subjects the summary statistics stay highest in every cohort and probe. The canonical RTRBM gives higher random-forest accuracy than the four learned baselines in both cohorts, with $0.542$ against $0.456$ to $0.515$ in cohort~1 and $0.602$ against $0.413$ to $0.559$ in cohort~2. When we resample subjects (\S\ref{sec:inference}), all four random-forest contrasts hold after Holm correction in cohort~1 (differences $+0.039$ to $+0.094$, Holm $p\le0.003$). In cohort~2 three of the four hold (frame-wise PCA $+0.187$, MLP autoencoder $+0.105$, GRU autoencoder $+0.119$; Holm $p\le0.006$) and the contrast with window PCA does not ($+0.034$, Holm $p=0.10$). In the linear probe the canonical embeddings are better than all four learned baselines in cohort~2 (differences $+0.065$ to $+0.130$, Holm $p\le0.04$) and than none in cohort~1 (largest difference $+0.031$, with window PCA, Holm $p=0.34$). The $1\times$ model shows the same random-forest pattern (all four baselines in cohort~1, Holm $p<10^{-4}$; three of four in cohort~2), and in the linear probe it is better than window PCA in cohort~1 ($+0.051$, Holm $p=0.039$) and than frame-wise PCA, window PCA and the MLP autoencoder in cohort~2 ($+0.074$ to $+0.095$, Holm $p\le0.009$).
```

REPLACE WITH:
```latex
Table~\ref{tab:gait} gives the held-out-subject accuracies of the two \RB{probes for the canonical RTRBM and the secondary $1\times$ model.} \RA{Accuracy varies widely between subjects (SD 0.10--0.18; Table~\ref{tab:subject_acc}), and averaged over subjects the summary statistics stay highest in every cohort and probe.} \RB{The canonical} RTRBM gives \RB{higher} random-forest accuracy \RB{than} the four learned baselines in \RB{both cohorts, with $0.542$ against $0.456$ to $0.515$ in} \RA{cohort~1} and \RB{$0.602$} against $0.413$ to $0.559$ in cohort~2. \RA{When we resample subjects (\S\ref{sec:inference}), all} four \RA{random-forest} contrasts hold after Holm correction in \RA{cohort~1 (differences} \RB{$+0.039$} to \RB{$+0.094$}, Holm \RB{$p\le0.003$}\RA{). In cohort~2 three of the four hold (frame-wise PCA} \RB{$+0.187$}\RA{, MLP autoencoder} \RB{$+0.105$}\RA{, GRU autoencoder} \RB{$+0.119$}; \RA{Holm $p\le0.006$)} \RB{and} \RA{the contrast with window PCA does not (}\RB{$+0.034$}\RA{,} \RB{Holm $p=0.10$). In the linear probe the canonical embeddings are better than all four learned baselines in cohort~2 (differences $+0.065$ to $+0.130$, Holm $p\le0.04$) and than none in cohort~1 (largest difference $+0.031$, with window PCA, Holm $p=0.34$). The $1\times$ model shows the same random-forest pattern (all four baselines in cohort~1, Holm $p<10^{-4}$; three of four in cohort~2), and in} the linear \RB{probe it is} better \RB{than window PCA in cohort~1 ($+0.051$, Holm $p=0.039$) and} than frame-wise PCA, window PCA and the MLP autoencoder in cohort~2 \RB{(}\RA{$+0.074$} to \RA{$+0.095$, Holm $p\le0.009$}\RB{).}
```

### 50. table [h] Walking-speed accuracy on unseen subjects, mean (SD) over te…

FIND:
```latex
\begin{table}[h]
\caption{Walking-speed accuracy on unseen subjects, mean (SD) over ten subject-level splits (seeds 11--20 for cohort~1 and 1--10 for cohort~2; chance $=0.333$; the frame-wise PCA embedding has 18 dimensions in cohort~2, Table~\ref{tab:dims}). RTRBM: canonical learned-variance Gaussian RTRBM, with the $0.01\times$ learning-rate multiplier on $\mathbf{W}'$ fixed on the reach data; RTRBM $1\times$: secondary model whose multiplier we selected with walking-speed labels (\S\ref{sec:training}); $\mathbf{W}'=0$ removes the recurrence, which makes the model a standard frame-wise Gaussian RBM mean-pooled over the window; Stats: per-channel mean, standard deviation, minimum and maximum of the window (no training). Bold: best in row.}
\label{tab:gait}
\begin{center}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & Probe & RTRBM & RTRBM $1\times$ & $\mathbf{W}'=0$ & PCA frame & PCA window & MLP-AE & GRU-AE & Stats \\
\midrule
Cohort 1 & linear & 0.496 (0.035) & 0.514 (0.047) & 0.470 (0.040) & 0.504 (0.051) & 0.465 (0.033) & 0.503 (0.031) & 0.497 (0.035) & \textbf{0.731} (0.050) \\
(57 subj.) & random forest & 0.542 (0.025) & 0.577 (0.048) & 0.515 (0.033) & 0.456 (0.023) & 0.515 (0.026) & 0.463 (0.048) & 0.466 (0.039) & \textbf{0.649} (0.050) \\
\midrule
Cohort 2 & linear & 0.554 (0.085) & 0.529 (0.072) & 0.518 (0.066) & 0.437 (0.077) & 0.455 (0.080) & 0.445 (0.085) & 0.499 (0.093) & \textbf{0.567} (0.080) \\
(14 subj.) & random forest & 0.602 (0.090) & 0.610 (0.088) & 0.591 (0.115) & 0.413 (0.079) & 0.559 (0.073) & 0.498 (0.103) & 0.479 (0.077) & \textbf{0.649} (0.070) \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[h]
\caption{Walking-speed accuracy on unseen \RB{subjects, mean (SD)} over ten subject-level \RB{splits (seeds} \RA{11--20 for cohort~1 and 1--10 for cohort~2;} chance $=0.333$\RA{; the frame-wise PCA embedding has 18 dimensions in cohort~2, Table~\ref{tab:dims}}). RTRBM: \RB{canonical} learned-variance Gaussian \RB{RTRBM, with the $0.01\times$ learning-rate multiplier on $\mathbf{W}'$ fixed on the reach data; RTRBM $1\times$: secondary model whose multiplier we selected with walking-speed labels (\S\ref{sec:training});} $\mathbf{W}'=0$ removes the \RA{recurrence, which makes the model a standard frame-wise Gaussian RBM mean-pooled over the window;} Stats: per-channel mean, standard deviation, minimum and maximum of the window (no training). Bold: best in row.}
\label{tab:gait}
\begin{center}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & Probe & RTRBM & RTRBM \RB{$1\times$} & $\mathbf{W}'=0$ & PCA frame & PCA window & MLP-AE & GRU-AE & Stats \\
\midrule
Cohort 1 & linear & \RB{0.496 (0.035)} & 0.514 \RB{(0.047)} & 0.470 \RB{(0.040)} & 0.504 \RB{(0.051)} & 0.465 \RB{(0.033)} & 0.503 \RB{(0.031)} & 0.497 \RB{(0.035)} & \RB{\textbf{0.731} (0.050)} \\
(57 subj.) & random forest & \RB{0.542 (0.025)} & 0.577 \RB{(0.048)} & 0.515 \RB{(0.033)} & 0.456 \RB{(0.023)} & 0.515 \RB{(0.026)} & 0.463 \RB{(0.048)} & 0.466 \RB{(0.039)} & \textbf{0.649} \RB{(0.050)} \\
\midrule
Cohort 2 & linear & \RB{0.554 (0.085)} & 0.529 \RB{(0.072)} & 0.518 \RB{(0.066)} & 0.437 \RB{(0.077)} & 0.455 \RB{(0.080)} & \RB{0.445 (0.085)} & \RB{0.499 (0.093)} & \textbf{0.567} \RB{(0.080)} \\
(14 subj.) & random forest & \RB{0.602 (0.090)} & 0.610 \RB{(0.088)} & 0.591 \RB{(0.115)} & 0.413 \RB{(0.079)} & 0.559 \RB{(0.073)} & 0.498 \RB{(0.103)} & 0.479 \RB{(0.077)} & \textbf{0.649} \RB{(0.070)} \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

### 51. Removing the recurrence from the canonical model lowers accuracy in co…

FIND:
```latex
Removing the recurrence from the canonical model lowers accuracy in cohort~1 by $0.025$ with the random forest (subject-level 95\% CI $[+0.006,+0.044]$, Holm $p=0.014$) and by $0.035$ with the linear probe ($[+0.012,+0.058]$, Holm $p=0.010$); in cohort~2 the differences are indistinguishable from zero ($+0.001$, $[-0.028,+0.025]$, and $+0.035$, $[-0.022,+0.099]$). The $1\times$ model shows larger cohort-1 differences ($+0.061$ and $+0.055$, Holm $p\le0.001$) and the same near-zero cohort-2 differences ($+0.004$ and $-0.001$). The cohort-1 gain does not depend on frame order at test time, and retraining on frame-shuffled windows lowers the random-forest accuracy by $0.018$ (canonical) and $0.025$ ($1\times$), which is not significant after correction (\S\ref{sec:order}). Under per-split learning-rate selection the canonical model's cohort-1 gain loses significance (\S\ref{sec:tuning}). These statements apply to only these cohorts and this task.
```

REPLACE WITH:
```latex
Removing the recurrence \RB{from the canonical model} lowers accuracy in cohort~1 \RA{by} \RB{$0.025$} \RA{with the random forest (subject-level 95}\% CI \RB{$[+0.006,+0.044]$}\RA{, Holm} \RB{$p=0.014$}) \RA{and} by \RB{$0.035$} \RA{with the linear probe (}\RB{$[+0.012,+0.058]$}\RA{, Holm} \RB{$p=0.010$}\RA{);} in cohort~2 \RA{the differences are indistinguishable from zero (}\RB{$+0.001$}\RA{,} \RB{$[-0.028,+0.025]$}\RA{,} and \RB{$+0.035$}\RA{,} \RB{$[-0.022,+0.099]$). The $1\times$ model shows larger cohort-1 differences ($+0.061$ and $+0.055$, Holm $p\le0.001$) and} \RA{the} \RB{same near-zero cohort-2 differences ($+0.004$ and $-0.001$}\RA{). The cohort-1 gain does not depend on frame order at test} \RB{time,} \RA{and retraining on frame-shuffled windows lowers} \RB{the random-forest accuracy} \RA{by} \RB{$0.018$ (canonical) and} \RA{$0.025$} \RB{($1\times$),} \RA{which} is not \RA{significant after correction (\S\ref{sec:order}}\RB{). Under per-split learning-rate selection the canonical model's cohort-1 gain loses significance (\S\ref{sec:tuning}}\RA{). These statements apply} to \RA{only} these cohorts and \RA{this} task.
```

### 52. The training-free summary-statistics baseline is stronger than the RTR…

FIND:
```latex
The training-free summary-statistics baseline is stronger than the RTRBM embedding. In cohort~1, it reaches $0.731$ with the linear probe and $0.649$ with the random forest, compared to $0.496$ and $0.542$ for the canonical RTRBM (subject-level differences $+0.223$, 95\% CI $[+0.168,+0.276]$, and $+0.116$, CI $[+0.077,+0.153]$; Holm $p=4\times10^{-5}$ for both over the four contrasts). In cohort~2, it is numerically higher as well ($0.567$ and $0.649$ against $0.554$ and $0.602$), but the differences are within noise ($+0.004$, CI $[-0.049,+0.045]$, and $+0.076$, CI $[-0.005,+0.146]$; Holm $p=0.91$ and $0.19$). The $1\times$ model gives the same picture (cohort~1 $+0.203$ and $+0.080$, Holm $p\le9\times10^{-5}$; cohort~2 Holm $p\ge0.23$). So the advantage over frame-wise and window PCA and over the autoencoders does not show that the RTRBM extracts walking-speed information that simple hand-crafted features lack. The summary statistics use 264 dimensions in cohort~1 ($4.1\times$ the 64-dimensional embeddings) and 72 in cohort~2 ($1.1\times$), and we ran this comparison after seeing the other results.
```

REPLACE WITH:
```latex
The training-free summary-statistics baseline is stronger than the RTRBM embedding. In cohort~1, it reaches \RB{$0.731$} with the linear probe and $0.649$ with the random forest, compared to \RB{$0.496$} and \RB{$0.542$} for the \RB{canonical} RTRBM \RA{(subject-level} differences \RB{$+0.223$}, 95\% CI \RB{$[+0.168,+0.276]$}, and \RB{$+0.116$}, CI \RB{$[+0.077,+0.153]$}; Holm \RA{$p=4\times10^{-5}$} \RB{for both} over the four contrasts). In cohort~2, it is numerically higher as well ($0.567$ and $0.649$ against \RB{$0.554$} and \RB{$0.602$}), but the differences are within noise (\RB{$+0.004$}, CI \RB{$[-0.049,+0.045]$}\RA{, and} \RB{$+0.076$}\RA{, CI} \RB{$[-0.005,+0.146]$}; Holm \RB{$p=0.91$} \RA{and} \RB{$0.19$). The $1\times$ model gives the same picture (cohort~1 $+0.203$ and $+0.080$, Holm $p\le9\times10^{-5}$; cohort~2 Holm $p\ge0.23$}). So the advantage over frame-wise and window PCA and over the autoencoders does not show that the RTRBM extracts walking-speed information that simple hand-crafted features lack. The summary statistics use \RA{264} dimensions \RA{in cohort~1 ($4.1\times$} the 64-dimensional \RA{embeddings) and 72 in cohort~2 ($1.1\times$),} and we \RA{ran} this comparison \RA{after seeing} the \RA{other results.}
```

### 53. Learned variance versus recurrence. To separate the two parts of the m…

FIND:
```latex
\paragraph{Learned variance versus recurrence.} To separate the two parts of the model, we retrained the canonical and $\mathbf{W}'=0$ models on all three datasets with $\boldsymbol{\sigma}$ fixed at 1 and everything else unchanged (Appendix~\ref{app:variance}). With fixed variance, removing $\mathbf{W}'$ changes no probe in any dataset (Holm $p\ge0.11$). Learning the variance raises the random-forest accuracy of the recurrent model by $0.039$ in cohort~1 (95\% CI $[+0.018,+0.060]$, Holm $p=0.001$) and by $0.129$ in cohort~2 ($[+0.078,+0.185]$, Holm $p=0.002$), and without it the advantage over window PCA vanishes in cohort~1 ($+0.001$) and reverses in cohort~2 ($-0.095$, Holm $p=0.007$). The random-forest advantage on gait therefore depends largely on the learned variance. Fixed variance does better on reach joint speed ($+0.125$ and $+0.085$ for the two models) and on the cohort-1 linear probe ($+0.037$ and $+0.050$; Holm $p\le0.03$ for all four). These runs reuse the learning rates of the learned-variance models.
```

REPLACE WITH:
```latex
\paragraph{Learned variance versus recurrence.} \RC{To separate the two parts of the model, we retrained the canonical and $\mathbf{W}'=0$ models on all three datasets with $\boldsymbol{\sigma}$ fixed at 1 and everything else unchanged (Appendix~\ref{app:variance}). With fixed variance, removing $\mathbf{W}'$ changes no probe in any dataset (Holm $p\ge0.11$). Learning the variance raises the random-forest accuracy of the recurrent model by $0.039$ in cohort~1 (95\% CI $[+0.018,+0.060]$, Holm $p=0.001$) and by $0.129$ in cohort~2 ($[+0.078,+0.185]$, Holm $p=0.002$), and without it the advantage over window PCA vanishes in cohort~1 ($+0.001$) and reverses in cohort~2 ($-0.095$, Holm $p=0.007$). The random-forest advantage on gait therefore depends largely on the learned variance. Fixed variance does better on reach joint speed ($+0.125$ and $+0.085$ for the two models) and on the cohort-1 linear probe ($+0.037$ and $+0.050$; Holm $p\le0.03$ for all four). These runs reuse the learning rates of the learned-variance models.}
```

## Robustness to the Tuning Split

### 54. Overlap. Because all splits come from the same small pool ( sec:infere…

FIND:
```latex

\paragraph{Overlap.} Because all splits come from the same small pool (\S\ref{sec:inference}), the units used to tune the hyperparameters (seed-42 training and validation units) overlap with the test sets of the reported splits. Of the 15 seed-42 validation episodes of the reach study, 14 are a test episode in at least one of the ten reported splits (on average 2.5 per split); of the 8 seed-42 validation subjects of cohort~1, 6 are a test subject in at least one of the reported splits 11--20 (1.0 per split on average); of the 2 seed-42 validation subjects of cohort~2, both are (0.4 per split). Counting the seed-42 training units as well, 89\% (reach), 84\% (cohort~1) and 85\% (cohort~2) of the test units of a typical split went into the tuning runs. The selected hyperparameters (learning rates, $\mathbf{W}'$ multiplier) may therefore be slightly optimistic for the reported test sets. The $1\times$ gait multiplier is more affected, because we chose it with walking-speed labels (\S\ref{sec:training}), which is why the canonical model is primary.
```

REPLACE WITH:
```latex

\paragraph{Overlap.} \RB{Because all splits come from} the \RA{same small} \RB{pool (\S\ref{sec:inference}),} \RA{the units used to tune the hyperparameters (seed-42 training and validation units) overlap with the test sets of the reported splits. Of the 15 seed-42 validation episodes of the reach study, 14 are a test episode in at least one of the} ten \RA{reported splits (on average 2.5 per split); of the 8 seed-42 validation subjects of cohort~1, 6 are a test subject in at least one of the reported splits 11--20 (1.0 per split on average); of the 2 seed-42 validation subjects of cohort~2, both are (0.4 per split). Counting the seed-42 training} units \RA{as well, 89\% (reach), 84\% (cohort~1)} and \RA{85\% (cohort~2) of the test} units \RA{of a typical split went} into the \RA{tuning runs. The selected hyperparameters (learning rates, $\mathbf{W}'$ multiplier) may therefore be slightly optimistic for the reported test sets.} \RB{The $1\times$ gait multiplier is more affected, because we chose it with walking-speed labels (\S\ref{sec:training}), which is why the canonical model is primary.}
```

### 55. Per-split selection. To check that the conclusions do not depend on th…

FIND:
```latex
\paragraph{Per-split selection.} To check that the conclusions do not depend on this, we re-selected the learning rate separately for every split by the final-epoch validation MSE on that split's own validation units, which are disjoint from its test units, using the same criterion as before. The grids are $\{0.3, 1, 3\}$ for the canonical and $\mathbf{W}'=0$ reach models, $\{0.1, 0.3\}$ for cohort~1, $\{0.03, 0.1, 0.3\}$ for cohort~2, and $\{10^{-3}, 3\times10^{-3}\}$ for the MLP and GRU autoencoders in both cohorts (PCA and the summary statistics have no learning rate; the reach baselines keep their stored learning rates, and the cohort-1 grid has no value below 0.1 because on the seed-42 split 0.03 had a 3.6\% higher validation MSE than 0.1). In the reach study, both models select 1.0 in all ten splits, so the reach results do not change. In cohort~1 the canonical RTRBM selected 0.1 in six splits and 0.3 in four, the $1\times$ model 0.3 in nine and the $\mathbf{W}'=0$ model 0.1 in seven; in cohort~2 the canonical and $1\times$ models each selected 0.03, 0.1 and 0.3 in two, seven and one splits and the $\mathbf{W}'=0$ model in three, five and two; the autoencoders selected $10^{-3}$ in all splits but one. We use subject-level inference and the same Holm families as in \S\ref{sec:gait}.
\begin{itemize}
\item For the canonical model in cohort~1, the random-forest advantage over each of the four baselines is unchanged (differences $+0.057$ to $+0.112$, Holm $p<10^{-4}$), and no linear-probe contrast is significant. The difference to $\mathbf{W}'=0$ is $+0.029$ in the random forest (Holm $p=0.078$) and $+0.011$ in the linear probe (Holm $p=0.40$), so neither probe keeps a significant recurrence gain. The summary statistics remain better ($+0.217$ linear, $+0.098$ random forest; Holm $p<10^{-4}$).
\item For the canonical model in cohort~2, accuracy drops (linear $0.554\to0.484$, random forest $0.602\to0.566$). The random-forest advantage holds against frame-wise PCA and the GRU autoencoder (Holm $p\le0.019$) and not against the MLP autoencoder (Holm $p=0.052$) or window PCA, no linear-probe contrast is significant, and the difference to $\mathbf{W}'=0$ stays near zero. The summary statistics become significantly better ($+0.089$ linear, $+0.102$ random forest; Holm $p\le0.021$).
\item For the $1\times$ model in cohort~1, the random-forest advantage over each of the four baselines is unchanged (differences $+0.082$ to $+0.136$, Holm $p<10^{-4}$); in the linear probe only the contrast with window PCA holds ($+0.056$, Holm $p=0.027$). The RTRBM minus $\mathbf{W}'=0$ difference is $+0.053$ in the random forest ($[+0.029,+0.077]$, Holm $p=2\times10^{-4}$) but only $+0.030$ in the linear probe ($[+0.001,+0.060]$, Holm $p=0.055$, against $0.0013$ without re-selection). The summary statistics remain better ($+0.198$ linear, $+0.073$ random forest; Holm $p<10^{-3}$).
\item For the $1\times$ model in cohort~2, the random-forest advantage over frame-wise PCA, the MLP autoencoder and the GRU autoencoder is unchanged ($+0.229$, $+0.147$, $+0.159$; Holm $p\le0.004$) and the contrast with window PCA now holds ($+0.076$, $[+0.039,+0.111]$, Holm $p=0.005$; $+0.037$, Holm $p=0.10$ without re-selection). The RTRBM minus $\mathbf{W}'=0$ difference is $+0.014$ (linear, $[-0.025,+0.052]$) and $+0.059$ (random forest, $[+0.015,+0.104]$, Holm $p=0.07$), against $-0.001$ and $+0.004$ without re-selection; the summary statistics are not distinguishable from the RTRBM (Holm $p=0.75$).
\end{itemize}
For the $1\times$ model, no headline contrast changes sign under per-split selection except the near-zero cohort-2 linear-probe contrast with $\mathbf{W}'=0$ ($-0.001\to+0.014$), and the only change in significance in cohort~1 is the linear-probe recurrence contrast. Re-selection moves individual mean accuracies in that analysis by up to $0.028$, which gives a scale for the tuning noise; the cohort-2 recurrence comparison is within it. The canonical model is more sensitive to the learning rate; its cohort-2 mean accuracies move by up to $0.070$, and its cohort-2 contrasts with $\mathbf{W}'=0$ and with the GRU autoencoder (linear probe) change sign. For both models and in every analysis, the random-forest advantage over frame-wise PCA and the GRU autoencoder holds in both cohorts, as do the random-forest advantage over all four learned baselines and the lead of the summary statistics in cohort~1.
```

REPLACE WITH:
```latex
\paragraph{Per-split selection.} \RA{To check that the conclusions do not depend on this, we re-selected the learning rate separately for every split by the final-epoch validation MSE on that split's own validation units, which are disjoint from its test units, using the} same \RA{criterion as before. The grids are $\{0.3, 1, 3\}$ for the canonical and $\mathbf{W}'=0$ reach models, $\{0.1, 0.3\}$ for cohort~1, $\{0.03, 0.1, 0.3\}$ for cohort~2, and $\{10^{-3}, 3\times10^{-3}\}$ for the MLP and GRU autoencoders in both cohorts (PCA and the summary statistics have no learning rate; the reach baselines keep their stored learning rates, and the cohort-1 grid has no value below 0.1 because on the seed-42 split 0.03 had a 3.6\% higher validation MSE than 0.1). In the reach study, both models select 1.0 in all ten splits, so the reach results do not change. In cohort~1 the} \RB{canonical} \RA{RTRBM selected} \RB{0.1 in six splits and 0.3 in four, the $1\times$ model} \RA{0.3 in nine and the $\mathbf{W}'=0$ model 0.1 in seven; in cohort~2 the} \RB{canonical and $1\times$ models each} \RA{selected 0.03, 0.1 and 0.3 in two, seven and one splits and the $\mathbf{W}'=0$ model in three, five and two; the autoencoders selected $10^{-3}$ in all splits but one. We use subject-level inference and the same Holm families as in \S\ref{sec:gait}.}
\begin{itemize}
\item \RB{For the canonical model in cohort~1, the random-forest advantage over each of} \RA{the} \RB{four baselines is unchanged (differences $+0.057$ to $+0.112$, Holm $p<10^{-4}$), and no linear-probe contrast is significant. The difference to $\mathbf{W}'=0$ is $+0.029$ in the random forest (Holm $p=0.078$) and $+0.011$ in the linear probe (Holm $p=0.40$), so neither probe keeps a significant recurrence gain. The summary statistics remain better ($+0.217$ linear, $+0.098$ random forest; Holm $p<10^{-4}$).}
\item \RB{For the canonical model in cohort~2, accuracy drops (linear $0.554\to0.484$, random forest $0.602\to0.566$). The random-forest advantage holds against frame-wise PCA and the GRU autoencoder (Holm $p\le0.019$) and not against the MLP autoencoder (Holm $p=0.052$) or window PCA, no linear-probe contrast is significant, and the difference to $\mathbf{W}'=0$ stays near zero. The summary statistics become significantly better ($+0.089$ linear, $+0.102$ random forest; Holm $p\le0.021$).}
\item \RB{For the $1\times$ model in cohort~1, the} \RA{random-forest advantage over each of the four baselines is unchanged (differences $+0.082$ to $+0.136$, Holm $p<10^{-4}$); in the linear probe only the contrast} with \RA{window PCA holds ($+0.056$, Holm $p=0.027$). The RTRBM minus $\mathbf{W}'=0$ difference is $+0.053$ in the random forest ($[+0.029,+0.077]$, Holm $p=2\times10^{-4}$) but only $+0.030$ in the linear probe ($[+0.001,+0.060]$, Holm $p=0.055$, against $0.0013$ without re-selection). The summary statistics remain better ($+0.198$ linear, $+0.073$ random forest; Holm $p<10^{-3}$).}
\item \RB{For the $1\times$ model in cohort~2, the} \RA{random-forest advantage over frame-wise PCA, the MLP autoencoder and the GRU autoencoder is unchanged ($+0.229$, $+0.147$, $+0.159$; Holm $p\le0.004$) and the contrast with window PCA now holds ($+0.076$, $[+0.039,+0.111]$, Holm $p=0.005$; $+0.037$, Holm $p=0.10$ without re-selection). The RTRBM minus $\mathbf{W}'=0$ difference is $+0.014$ (linear, $[-0.025,+0.052]$) and $+0.059$ (random forest, $[+0.015,+0.104]$, Holm $p=0.07$), against $-0.001$ and $+0.004$ without re-selection; the summary statistics are not distinguishable from the RTRBM (Holm $p=0.75$).}
\end{itemize}
\RB{For the $1\times$ model, no} \RA{headline contrast changes sign under per-split selection except the near-zero cohort-2 linear-probe contrast with $\mathbf{W}'=0$ ($-0.001\to+0.014$), and the only change in significance in cohort~1 is the linear-probe recurrence contrast. Re-selection moves individual mean accuracies} \RB{in that analysis} \RA{by up to $0.028$, which gives a scale for the tuning noise; the cohort-2 recurrence comparison is within it.} \RB{The canonical model is more sensitive to the learning rate; its cohort-2 mean accuracies move by up to $0.070$, and its cohort-2 contrasts with $\mathbf{W}'=0$ and with the GRU autoencoder (linear probe) change sign. For both models and in every analysis, the random-forest advantage over frame-wise PCA and the GRU autoencoder holds in both cohorts, as do the random-forest advantage over all four learned baselines and the lead of the summary statistics in cohort~1.}
```

### 56. Label-free multiplier selection. We also let every split choose the mu…

FIND:
```latex
\paragraph{Label-free multiplier selection.} We also let every split choose the multiplier by the same validation criterion, among $\{0.01, 1\}$ in cohort~1 and $\{0.01, 0.1, 1\}$ in cohort~2. Cohort~1 chooses $0.01$ in eight splits, and all its conclusions in \S\ref{sec:gait} hold (difference to $\mathbf{W}'=0$ $+0.032$, Holm $p=0.005$, random forest, and $+0.033$, Holm $p=0.013$, linear). Cohort~2 chooses $1$ in eight splits; its random-forest results are unchanged, no linear-probe contrast with a learned baseline remains significant, and the difference to $\mathbf{W}'=0$ stays near zero.
```

REPLACE WITH:
```latex
\paragraph{Label-free multiplier selection.} \RB{We also let every split choose the multiplier by the same validation criterion, among $\{0.01, 1\}$ in cohort~1 and $\{0.01, 0.1, 1\}$ in cohort~2. Cohort~1 chooses $0.01$ in eight splits, and all its conclusions in \S\ref{sec:gait} hold (difference to $\mathbf{W}'=0$ $+0.032$, Holm $p=0.005$, random forest, and $+0.033$, Holm $p=0.013$, linear). Cohort~2 chooses $1$ in eight splits; its random-forest results are unchanged, no linear-probe contrast with a learned baseline remains significant, and the difference to $\mathbf{W}'=0$ stays near zero.}
```

### 57. table [h] Subject-level walking-speed accuracy: mean (SD) over the sub…

FIND:
```latex
\begin{table}[h]
\caption{Subject-level walking-speed accuracy: mean (SD) over the subjects that appear in at least one test set (48 in cohort~1, 11 in cohort~2); each subject's accuracy is first averaged over its test appearances, so every subject has equal weight. Columns as in Table~\ref{tab:gait}.}
\label{tab:subject_acc}
\begin{center}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & Probe & RTRBM & RTRBM $1\times$ & $\mathbf{W}'=0$ & PCA frame & PCA window & MLP-AE & GRU-AE & Stats \\
\midrule
Cohort 1 & linear & 0.512 (0.128) & 0.531 (0.148) & 0.477 (0.139) & 0.509 (0.158) & 0.480 (0.152) & 0.511 (0.151) & 0.505 (0.153) & 0.734 (0.182) \\
 & random forest & 0.554 (0.114) & 0.589 (0.128) & 0.528 (0.111) & 0.460 (0.104) & 0.514 (0.113) & 0.476 (0.130) & 0.475 (0.116) & 0.669 (0.155) \\
\midrule
Cohort 2 & linear & 0.557 (0.117) & 0.522 (0.097) & 0.523 (0.122) & 0.427 (0.104) & 0.447 (0.108) & 0.438 (0.104) & 0.493 (0.133) & 0.561 (0.126) \\
 & random forest & 0.588 (0.135) & 0.591 (0.152) & 0.587 (0.134) & 0.400 (0.107) & 0.554 (0.107) & 0.482 (0.120) & 0.469 (0.105) & 0.664 (0.163) \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[h]
\caption{\RA{Subject-level walking-speed accuracy: mean (SD) over the subjects that appear in} at least \RA{one test set (48 in cohort~1, 11 in cohort~2); each subject's accuracy is first averaged over its test appearances, so every subject has equal weight.} \RB{Columns as in Table~\ref{tab:gait}.}}
\label{tab:subject_acc}
\begin{center}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & \RA{Probe} & \RA{RTRBM} & \RA{RTRBM} \RB{$1\times$} & \RA{$\mathbf{W}'=0$} & \RA{PCA frame} & \RA{PCA window} & \RA{MLP-AE} & \RA{GRU-AE} & \RA{Stats} \\
\midrule
\RA{Cohort 1} & \RA{linear} & \RB{0.512 (0.128)} & \RA{0.531 (0.148)} & \RA{0.477 (0.139)} & \RA{0.509 (0.158)} & \RA{0.480 (0.152)} & \RA{0.511 (0.151)} & \RA{0.505 (0.153)} & \RA{0.734 (0.182)} \\
 & \RA{random forest} & \RB{0.554 (0.114)} & \RA{0.589 (0.128)} & \RA{0.528 (0.111)} & \RA{0.460 (0.104)} & \RA{0.514 (0.113)} & \RA{0.476 (0.130)} & \RA{0.475 (0.116)} & \RA{0.669 (0.155)} \\
\midrule
\RA{Cohort 2} & \RA{linear} & \RB{0.557 (0.117)} & \RA{0.522 (0.097)} & \RA{0.523 (0.122)} & \RA{0.427 (0.104)} & \RA{0.447 (0.108)} & \RA{0.438 (0.104)} & \RA{0.493 (0.133)} & \RA{0.561 (0.126)} \\
 & \RA{random forest} & \RB{0.588 (0.135)} & \RA{0.591} \RB{(0.152)} & \RA{0.587 (0.134)} & \RA{0.400 (0.107)} & \RA{0.554 (0.107)} & \RA{0.482 (0.120)} & \RA{0.469 (0.105)} & \RA{0.664 (0.163)} \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

## Discussion

### 58. One likely reason for the W '=0 result is that a model can solve recon…

FIND:
```latex
One likely reason for the $\mathbf{W}'=0$ result is that a model can solve reconstruction without memory; the canonical and $\mathbf{W}'=0$ models reach the same reconstruction error (\S\ref{sec:wprime}), so a reconstruction-based objective gives $\mathbf{W}'$ little to learn. We therefore read the null as a property of reconstruction-based training on this dataset; it does not show that recurrence cannot help. A larger learning rate for $\mathbf{W}'$ does not produce consistent benefits across reach outcomes (\S\ref{sec:mult}), and in the larger gait cohort, the small gain from recurrence survives removing frame order at test time, shrinks by an amount that does not survive multiple-comparison correction when we remove frame order during training (\S\ref{sec:order}), and loses significance for the canonical model under per-split learning-rate selection (\S\ref{sec:tuning}). The canonical models also make little use of $\mathbf{W}'$ (\S\ref{sec:mult}). On the reach data, $k$-means on the raw windows recovers the same structure as $k$-means on the embeddings, so this structure comes from the data more than from the encoder. Together, these results and the summary-statistics baseline support the RTRBM as a competitive unsupervised encoder and do not support the claim that its recurrent structure makes it competitive. The fixed-variance control points to the learned variance as the main source of the gait advantage (\S\ref{sec:gait}).
```

REPLACE WITH:
```latex
One likely reason for the $\mathbf{W}'=0$ result is that \RA{a model} can \RA{solve reconstruction} without memory; the canonical and $\mathbf{W}'=0$ models reach the same reconstruction error (\S\ref{sec:wprime}), so a reconstruction-based objective gives $\mathbf{W}'$ little to learn. We therefore \RA{read} the null as a property of reconstruction-based training on this \RA{dataset; it does not show that recurrence cannot help. A larger learning rate for $\mathbf{W}'$ does not produce consistent benefits across reach outcomes (\S\ref{sec:mult}), and in the larger gait cohort,} \RB{the small gain from} \RA{recurrence survives removing frame order at test} \RB{time, shrinks} \RA{by an amount that does not survive multiple-comparison} \RB{correction} \RA{when we remove} \RB{frame order} \RA{during training (\S\ref{sec:order}}\RB{), and loses significance for the canonical model under per-split learning-rate selection (\S\ref{sec:tuning}}\RA{).} \RB{The canonical models also make little use of $\mathbf{W}'$ (\S\ref{sec:mult}). On the reach data, $k$-means on the raw windows recovers the same structure as $k$-means on the embeddings, so this structure comes from the data more than from the encoder.} \RA{Together, these results and the summary-statistics baseline support the RTRBM as a competitive unsupervised encoder and do not support the claim that its recurrent structure makes it competitive.} \RC{The fixed-variance control points to the learned variance as the main source of the gait advantage (\S\ref{sec:gait}).}
```

### 59. Our comparisons cover only PCA, frame-wise and recurrent autoencoders,…

FIND:
```latex
Our comparisons cover only PCA, frame-wise and recurrent autoencoders, per-window summary statistics, and the non-recurrent ablation of the same model. We did not compare against recent self-supervised temporal encoders (for example T-Loss, TNC and TS2Vec~\citep{franceschi2019unsupervised,tonekaboni2021unsupervised,yue2022ts2vec}), which are more complex and require their own training objective; we therefore make no claim of superiority over the state of the art, and the conclusions above hold only relative to the baselines tested. Because the summary statistics already match or exceed the learned embeddings on gait, a more complex learned representation is only worth pursuing if it improves on them.
```

REPLACE WITH:
```latex
\RA{Our comparisons cover only PCA, frame-wise and recurrent autoencoders, per-window summary statistics, and the non-recurrent ablation of the same model. We did not compare against recent self-supervised temporal encoders (for example T-Loss, TNC and TS2Vec~\citep{franceschi2019unsupervised,tonekaboni2021unsupervised,yue2022ts2vec}), which are more complex and require their own training objective; we therefore make no claim of superiority over the state of the art, and the conclusions above hold only relative to the baselines tested. Because the summary statistics already match or exceed the learned embeddings on gait, a more complex learned representation is only worth pursuing if it improves on them.}
```

### 60. The data used in this study is intentionally limited in scope. Each ep…

FIND:
```latex
The data used in this study is intentionally limited in scope. Each episode uses a random action policy on a single fixed target, which gives us windows that are kinematically diverse but behaviorally uniform. Instead, variable-target reaching or task-directed policies would give the encoder more to differentiate and likely, as a result, produce richer cluster structure.
```

REPLACE WITH:
```latex
The data used in this study is intentionally limited in scope. Each episode uses a random action policy on a single fixed target, which gives us windows that are kinematically diverse but behaviorally \RA{uniform. Instead,} variable-target \RA{reaching or} task-directed \RA{policies} would give the encoder more to differentiate and likely, as a result, produce richer cluster structure.
```

### 61. For future SIT-FUSE applications to sequential data, the RTRBM/RTDBN e…

FIND:
```latex
For future SIT-FUSE applications to sequential data, the RTRBM/RTDBN embedding is a compact (64-dimensional) window descriptor that a nonlinear probe or a clustering stage can use directly, although on gait, simple per-channel summary statistics do at least as well (\S\ref{sec:gait}). The per-window outputs and TimeSHAP reports of the SIT-FUSE integration (\S\ref{sec:software}) let users inspect the resulting clusters by channel and time step. Larger and more varied cohorts and joint training with the information-theoretic clustering head are natural next evaluations.
```

REPLACE WITH:
```latex
For future SIT-FUSE applications to sequential data, the RTRBM/RTDBN embedding is a compact (64-dimensional) window descriptor that a nonlinear probe or a clustering stage can use directly, \RA{although} on \RA{gait,} simple per-channel summary statistics \RA{do at least as well} (\S\ref{sec:gait}). The per-window outputs and TimeSHAP reports of the SIT-FUSE integration (\S\ref{sec:software}) \RA{let users inspect} the resulting clusters by channel and time step. \RA{Larger} and more varied cohorts and joint training with the information-theoretic clustering head are natural next evaluations.
```

## Conclusion

### 62. RTVarianceGaussianRBM, with its per-feature learned variance, a valida…

FIND:
```latex
RTVarianceGaussianRBM, with its per-feature learned variance, a validation-selected learning rate and a two-phase warmup schedule, reconstructs held-out reaching windows far better than Bernoulli or fixed-variance alternatives (median $R^2$ 0.61 versus 0.09 and 0.57; ten seeds). The RTDBN collapses the resulting temporal hidden states into fixed-length embeddings whose $k$-means clusters carry a reading in terms of distance to the target and closing rate and transfer to held-out episodes, although $k$-means on the raw windows recovers this structure equally well. On two real gait cohorts the same embeddings classify walking speed in held-out subjects better than PCA and autoencoder embeddings under a random-forest probe (against three of four baselines in the smaller cohort), but not better than per-channel summary statistics, and fixing the variance shrinks or removes this advantage; removing the recurrent connection causes no measurable loss on the reach data or in the smaller cohort, and its small gain in the larger cohort loses significance under per-split learning-rate selection, with no significant evidence that it comes from frame order. Finally, the verified implementation runs end to end inside SIT-FUSE, from pretraining and clustering to per-window outputs and TimeSHAP attributions.
```

REPLACE WITH:
```latex
RTVarianceGaussianRBM, with its per-feature learned variance, a validation-selected learning rate and a two-phase warmup schedule, reconstructs held-out reaching windows far better than Bernoulli or fixed-variance alternatives (median $R^2$ 0.61 versus 0.09 and 0.57; ten seeds). The RTDBN collapses the resulting temporal hidden states into fixed-length embeddings whose $k$-means clusters carry a reading in terms of distance to the target and closing rate and transfer to held-out \RB{episodes, although $k$-means on the raw windows recovers this structure equally well.} On two real gait cohorts the same embeddings classify walking speed in held-out subjects better than PCA and autoencoder embeddings under a random-forest \RA{probe (against three of four baselines in the smaller cohort),} but not better than per-channel summary \RC{statistics, and fixing the variance shrinks or removes this advantage;} \RA{removing the recurrent connection causes no measurable loss on the reach data or in the smaller cohort,} and \RB{its small} \RA{gain in the larger} \RB{cohort loses significance under per-split learning-rate selection, with no significant evidence that it comes from frame order.} \RA{Finally,} the verified implementation runs end to end inside SIT-FUSE, from pretraining and clustering to per-window outputs and TimeSHAP attributions.
```

### 63. * Broader Impact Statement This work develops unsupervised tools for a…

FIND:
```latex
\subsubsection*{Broader Impact Statement}
This work develops unsupervised tools for analyzing biomechanical movement data. The simulated experiments use synthetic data, while the gait experiments use two publicly released datasets of healthy adults walking on a treadmill, with subjects identified only by code. The first dataset is released under a CC BY 4.0 license with written informed consent and institutional review board approval \citep{katmah2026multimodal}; the second is distributed through SimTK under a CC BY 4.0 use agreement \citep{bailey2021simtk}, and its publication reports approval by the Research Ethics Board of the University of Ottawa (H-01-21-6261) and informed consent from all participants \citep{bailey2021validity}. These methods make no clinical decisions, and any downstream use would need additional validation; we are also not aware of any significant negative impacts.
```

REPLACE WITH:
```latex
\subsubsection*{Broader Impact Statement}
This work develops unsupervised tools for analyzing biomechanical movement data. The simulated experiments use synthetic \RA{data, while} the gait experiments use two publicly released datasets of healthy adults walking on a treadmill, with subjects identified only by code. The first dataset is released under a CC BY 4.0 license with written informed consent and institutional review board approval \citep{katmah2026multimodal}; the second is distributed through SimTK \RB{under a CC BY 4.0 use agreement} \citep{bailey2021simtk}\RB{, and} its \RB{publication reports approval by the Research Ethics Board of the University of Ottawa (H-01-21-6261) and informed consent from all participants} \citep{bailey2021validity}. \RA{These} methods make no clinical decisions, and any downstream use would need additional validation; we are \RA{also} not aware of \RA{any} significant negative impacts.
```

## Implementation Details

### 64. We selected hyperparameters by final-epoch validation reconstruction M…

FIND:
```latex
We selected hyperparameters by final-epoch validation reconstruction MSE on one split (seed 42), fitting on that split's training units; the grids were learning rate $\in \{0.001, 0.003, \ldots, 100\}$ (screening for 10 epochs at coarse spacing, then 30 epochs at $\{0.1, 0.3, 1, 3\}$ for the variance-Gaussian family), and the $\mathbf{W}'$ learning-rate multiplier $\in \{0.01, 0.1, 1\}$ on the reach data. The seed-42 split is a different random partition from the reported ones and still overlaps their test sets (\S\ref{sec:tuning}). Appendix~\ref{app:config} lists the full configuration.
```

REPLACE WITH:
```latex
\RA{We} selected \RA{hyperparameters} by \RA{final-epoch} validation reconstruction MSE on one \RA{split} (seed \RA{42), fitting on that split's training units;} the grids were learning rate $\in \{0.001, 0.003, \ldots, 100\}$ (screening for 10 epochs at coarse spacing, then 30 epochs at $\{0.1, 0.3, 1, 3\}$ for the variance-Gaussian family), and the $\mathbf{W}'$ learning-rate multiplier $\in \{0.01, 0.1, 1\}$ \RB{on the reach data. The} \RA{seed-42 split is a different random partition from the reported ones and still overlaps their test sets (\S\ref{sec:tuning}).} \RC{Appendix~\ref{app:config} lists the full configuration.}
```

## Window-Length and Hidden-Size Ablation

### 65. We vary T 10, 20, 30, 40 (with n_h = 64 fixed) and n_h 32, 64, 128 (wi…

FIND:
```latex

We vary $T \in \{10, 20, 30, 40\}$ (with $n_h = 64$ fixed) and $n_h \in \{32, 64, 128\}$ (with $T = 20$ fixed), measuring reconstruction MSE, silhouette score, and normalized entropy (Table~\ref{tab:ablation}).
```

REPLACE WITH:
```latex

\RA{We vary $T \in \{10, 20, 30, 40\}$ (with $n_h = 64$ fixed) and $n_h \in \{32, 64, 128\}$ (with $T = 20$ fixed), measuring reconstruction MSE, silhouette score, and normalized entropy (Table~\ref{tab:ablation}).}
```

### 66. table [t] Ablation results (five seeds, mean; learning rates selected …

FIND:
```latex
\begin{table}[t]
\caption{Ablation results (five seeds, mean; learning rates selected at $T=20$, $n_h=64$ and not re-tuned). We sum test MSE over the window ($\pm$ SD over seeds); MSE$/(Tn_v)$ divides it by $T \times 80$ to make window lengths comparable; $R^2$ is the median per-channel held-out value. All configurations produce 10 populated clusters.}
\label{tab:ablation}
\begin{center}
\begin{tabular}{lrrrrr}
\toprule
Configuration & Test MSE & MSE$/(Tn_v)$ & Median $R^2$ & Silhouette & $H_{\text{norm}}$ \\
\midrule
$T=10$, $n_h=64$ & 276 $\pm$ 14 & 0.345 & 0.610 & 0.148 & 0.976 \\
$T=20$, $n_h=64$ & 533 $\pm$ 26 & 0.333 & 0.610 & 0.153 & 0.978 \\
$T=30$, $n_h=64$ & 807 $\pm$ 65 & 0.336 & 0.602 & 0.143 & 0.969 \\
$T=40$, $n_h=64$ & 1034 $\pm$ 50 & 0.323 & 0.608 & 0.140 & 0.975 \\
\midrule
$T=20$, $n_h=32$ & 835 $\pm$ 49 & 0.522 & 0.549 & 0.212 & 0.974 \\
$T=20$, $n_h=64$ & 533 $\pm$ 26 & 0.333 & 0.610 & 0.153 & 0.978 \\
$T=20$, $n_h=128$ & 466 $\pm$ 64 & 0.291 & 0.678 & 0.141 & 0.977 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[t]
\caption{\RA{Ablation results (five seeds, mean; learning rates selected at $T=20$, $n_h=64$ and not re-tuned). We sum test MSE over the window ($\pm$ SD over seeds); MSE$/(Tn_v)$ divides it by $T \times 80$ to make window lengths comparable; $R^2$ is the median per-channel held-out value. All configurations produce 10 populated clusters.}}
\label{tab:ablation}
\begin{center}
\begin{tabular}{lrrrrr}
\toprule
\RA{Configuration} & \RA{Test MSE} & \RA{MSE$/(Tn_v)$} & \RA{Median $R^2$} & \RA{Silhouette} & \RA{$H_{\text{norm}}$} \\
\midrule
\RA{$T=10$, $n_h=64$} & \RA{276 $\pm$ 14} & \RA{0.345} & \RA{0.610} & \RA{0.148} & \RA{0.976} \\
\RA{$T=20$, $n_h=64$} & \RA{533 $\pm$ 26} & \RA{0.333} & \RA{0.610} & \RA{0.153} & \RA{0.978} \\
\RA{$T=30$, $n_h=64$} & \RA{807 $\pm$ 65} & \RA{0.336} & \RA{0.602} & \RA{0.143} & \RA{0.969} \\
\RA{$T=40$, $n_h=64$} & \RA{1034 $\pm$ 50} & \RA{0.323} & \RA{0.608} & \RA{0.140} & \RA{0.975} \\
\midrule
\RA{$T=20$, $n_h=32$} & \RA{835 $\pm$ 49} & \RA{0.522} & \RA{0.549} & \RA{0.212} & \RA{0.974} \\
\RA{$T=20$, $n_h=64$} & \RA{533 $\pm$ 26} & \RA{0.333} & \RA{0.610} & \RA{0.153} & \RA{0.978} \\
\RA{$T=20$, $n_h=128$} & \RA{466 $\pm$ 64} & \RA{0.291} & \RA{0.678} & \RA{0.141} & \RA{0.977} \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
```

### 67. Window length has almost no effect once we normalize reconstruction er…

FIND:
```latex
Window length has almost no effect once we normalize reconstruction error by the window size. MSE$/(Tn_v)$ is 0.32--0.35 and median $R^2$ is 0.60--0.61 for every $T$, and silhouette varies only between 0.140 and 0.153 (within roughly one seed SD). Hidden size matters for reconstruction, with median held-out $R^2$ rising from 0.549 at $n_h = 32$ to 0.610 at $n_h = 64$ and 0.678 at $n_h = 128$. Silhouette moves in the opposite direction (0.212, 0.153, 0.141).
```

REPLACE WITH:
```latex
\RA{Window length has almost no effect once we normalize reconstruction error by the window size. MSE$/(Tn_v)$ is 0.32--0.35 and median $R^2$ is 0.60--0.61 for every $T$, and silhouette varies only between 0.140 and 0.153 (within roughly one seed SD). Hidden size matters for reconstruction, with median held-out $R^2$ rising from 0.549 at $n_h = 32$ to 0.610 at $n_h = 64$ and 0.678 at $n_h = 128$. Silhouette moves in the opposite direction (0.212, 0.153, 0.141).}
```

## Supplementary: All-Cluster Kinematic Breakdown

### 68. Figure~ fig:cluster_supplement and Table~ tab:cluster_all10 extend Fig…

FIND:
```latex
Figure~\ref{fig:cluster_supplement} and Table~\ref{tab:cluster_all10} extend Figure~\ref{fig:cluster_examples} from the three largest clusters to all 10.
```

REPLACE WITH:
```latex
Figure~\ref{fig:cluster_supplement} and Table~\ref{tab:cluster_all10} extend Figure~\ref{fig:cluster_examples} \RA{from} the three \RA{largest clusters to all 10.}
```

## Clustering Baselines and Use of the Recurrent Connection

### 69. Table~ tab:cluster_baselines compares the k -means clustering of the R…

FIND:
```latex
Table~\ref{tab:cluster_baselines} compares the $k$-means clustering of the RTRBM embeddings on the reach data with the same clustering of other representations of the same windows, and Table~\ref{tab:wprime} shows how much the trained models use $\mathbf{W}'$. Frame-wise PCA keeps nearly all the variance of the 80 channels (Table~\ref{tab:baselines}), so its time-mean embedding clusters like the window means.
```

REPLACE WITH:
```latex
\RB{Table~\ref{tab:cluster_baselines} compares the $k$-means clustering of the RTRBM embeddings on the reach data with the same clustering of other representations of the same windows, and Table~\ref{tab:wprime} shows how much the trained models use $\mathbf{W}'$. Frame-wise PCA keeps nearly all the variance of the 80 channels (Table~\ref{tab:baselines}), so its time-mean embedding clusters like the window means.}
```

### 70. table [H] Reach clustering with k -means ( k=10 , 20 restarts) on diff…

FIND:
```latex
\begin{table}[H]
\caption{Reach clustering with $k$-means ($k=10$, 20 restarts) on different representations of the train+validation windows (ten seeds, mean (SD)). NMI is computed with ten equal-width episode-progress bins and with ten equal-frequency bins of the window-mean reach-error norm (reach distance); after 100 random permutations of the bin labels, the 99th percentile of NMI is at most 0.0025 for every representation. ARI is the adjusted Rand index between the cluster labels of two seeds on one common set of 13{,}200 windows (all 100 episodes), mean (SD) over the 45 seed pairs. We recompute the embeddings from the stored models and refit PCA on each split's training windows.}
\label{tab:cluster_baselines}
\begin{center}
\small
\begin{tabular}{lcccc}
\toprule
Representation & Dim. & NMI, episode progress & NMI, reach distance & Cross-seed ARI \\
\midrule
RTRBM, canonical & 64 & 0.265 (0.013) & 0.353 (0.029) & 0.634 (0.051) \\
RTRBM, $\mathbf{W}'=0$ & 64 & 0.268 (0.010) & 0.345 (0.024) & 0.643 (0.043) \\
\midrule
PCA, flattened windows & 64 & 0.263 (0.005) & 0.363 (0.008) & 0.859 (0.091) \\
PCA, frame-wise & 64 & 0.257 (0.005) & 0.365 (0.007) & 0.848 (0.075) \\
Frame-wise autoencoder & 64 & 0.261 (0.009) & 0.383 (0.008) & 0.607 (0.092) \\
Causal GRU autoencoder & 64 & 0.261 (0.009) & 0.386 (0.009) & 0.594 (0.086) \\
Raw standardized windows & 1600 & 0.263 (0.005) & 0.363 (0.008) & 0.845 (0.091) \\
Window means & 80 & 0.257 (0.005) & 0.365 (0.007) & 0.848 (0.075) \\
\midrule
\bottomrule
\end{tabular}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[H]
\caption{\RB{Reach clustering with $k$-means ($k=10$, 20 restarts) on different representations of the train+validation windows (ten seeds, mean (SD)). NMI is computed with ten equal-width episode-progress bins and with ten equal-frequency bins of the window-mean reach-error norm (reach distance); after 100 random permutations of the bin labels, the 99th percentile of NMI is at most 0.0025 for every representation. ARI is the adjusted Rand index between the cluster labels of two seeds on one common set of 13{,}200 windows (all 100 episodes), mean (SD) over the 45 seed pairs. We recompute the embeddings from the stored models and refit PCA on each split's training windows.}}
\label{tab:cluster_baselines}
\begin{center}
\small
\begin{tabular}{lcccc}
\toprule
\RB{Representation} & \RB{Dim.} & \RB{NMI, episode progress} & \RB{NMI, reach distance} & \RB{Cross-seed ARI} \\
\midrule
\RB{RTRBM, canonical} & \RB{64} & \RB{0.265 (0.013)} & \RB{0.353 (0.029)} & \RB{0.634 (0.051)} \\
\RB{RTRBM, $\mathbf{W}'=0$} & \RB{64} & \RB{0.268 (0.010)} & \RB{0.345 (0.024)} & \RB{0.643 (0.043)} \\
\midrule
\RB{PCA, flattened windows} & \RB{64} & \RB{0.263 (0.005)} & \RB{0.363 (0.008)} & \RB{0.859 (0.091)} \\
\RB{PCA, frame-wise} & \RB{64} & \RB{0.257 (0.005)} & \RB{0.365 (0.007)} & \RB{0.848 (0.075)} \\
\RB{Frame-wise autoencoder} & \RB{64} & \RB{0.261 (0.009)} & \RB{0.383 (0.008)} & \RB{0.607 (0.092)} \\
\RB{Causal GRU autoencoder} & \RB{64} & \RB{0.261 (0.009)} & \RB{0.386 (0.009)} & \RB{0.594 (0.086)} \\
\RB{Raw standardized windows} & \RB{1600} & \RB{0.263 (0.005)} & \RB{0.363 (0.008)} & \RB{0.845 (0.091)} \\
\RB{Window means} & \RB{80} & \RB{0.257 (0.005)} & \RB{0.365 (0.007)} & \RB{0.848 (0.075)} \\
\midrule
\bottomrule
\end{tabular}
\end{center}
\end{table}
```

### 71. table [H] Use of the recurrent connection, by learning-rate multiplier…

FIND:
```latex
\begin{table}[H]
\caption{Use of the recurrent connection, by learning-rate multiplier of $\mathbf{W}'$. Frobenius and spectral norms of $\mathbf{W}'$, Frobenius norm of $\mathbf{W}$ (means over the ten splits), and the ratio $\lVert\mathbf{W}'\hat{\mathbf{h}}_{t-1}\rVert/\lVert\mathbf{W}^{\top}(\mathbf{v}_t/\boldsymbol{\sigma}^2)\rVert$ of the recurrent to the data input to the hidden units, computed for every test window and step $t\ge2$ (median and interquartile range over window-steps, averaged over the splits; the bias $\mathbf{b}$ is excluded from both terms). The $\mathbf{W}'=0$ models have $\mathbf{W}'$ exactly zero.}
\label{tab:wprime}
\begin{center}
\small
\begin{tabular}{llcccc}
\toprule
Data & Multiplier & $\lVert\mathbf{W}'\rVert_F$ & $\lVert\mathbf{W}'\rVert_2$ & $\lVert\mathbf{W}\rVert_F$ & Recurrent/data input, median [IQR] \\
\midrule
Reach & $0.01\times$ (canonical) & 1.99 & 0.81 & 15.8 & 0.017 [0.015, 0.020] \\
Reach & $0.1\times$ & 16.4 & 6.69 & 14.6 & 0.154 [0.129, 0.181] \\
Reach & $1\times$ & 56.3 & 28.6 & 12.8 & 0.67 [0.52, 0.85] \\
\midrule
Gait, cohort 1 & $0.01\times$ (canonical) & 1.02 & 0.60 & 11.0 & 0.040 [0.032, 0.049] \\
Gait, cohort 1 & $1\times$ & 30.0 & 19.1 & 15.0 & 1.02 [0.76, 1.35] \\
\midrule
Gait, cohort 2 & $0.01\times$ (canonical) & 3.49 & 2.45 & 4.99 & 0.069 [0.053, 0.085] \\
Gait, cohort 2 & $0.1\times$ & 16.4 & 7.62 & 4.75 & 0.459 [0.381, 0.535] \\
Gait, cohort 2 & $1\times$ & 46.7 & 19.2 & 5.14 & 1.13 [0.95, 1.33] \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[H]
\caption{\RB{Use of the recurrent connection, by learning-rate multiplier of $\mathbf{W}'$. Frobenius and spectral norms of $\mathbf{W}'$, Frobenius norm of $\mathbf{W}$ (means over the ten splits), and the ratio $\lVert\mathbf{W}'\hat{\mathbf{h}}_{t-1}\rVert/\lVert\mathbf{W}^{\top}(\mathbf{v}_t/\boldsymbol{\sigma}^2)\rVert$ of the recurrent to the data input to the hidden units, computed for every test window and step $t\ge2$ (median and interquartile range over window-steps, averaged over the splits; the bias $\mathbf{b}$ is excluded from both terms). The $\mathbf{W}'=0$ models have $\mathbf{W}'$ exactly zero.}}
\label{tab:wprime}
\begin{center}
\small
\begin{tabular}{llcccc}
\toprule
\RB{Data} & \RB{Multiplier} & \RB{$\lVert\mathbf{W}'\rVert_F$} & \RB{$\lVert\mathbf{W}'\rVert_2$} & \RB{$\lVert\mathbf{W}\rVert_F$} & \RB{Recurrent/data input, median [IQR]} \\
\midrule
\RB{Reach} & \RB{$0.01\times$ (canonical)} & \RB{1.99} & \RB{0.81} & \RB{15.8} & \RB{0.017 [0.015, 0.020]} \\
\RB{Reach} & \RB{$0.1\times$} & \RB{16.4} & \RB{6.69} & \RB{14.6} & \RB{0.154 [0.129, 0.181]} \\
\RB{Reach} & \RB{$1\times$} & \RB{56.3} & \RB{28.6} & \RB{12.8} & \RB{0.67 [0.52, 0.85]} \\
\midrule
\RB{Gait, cohort 1} & \RB{$0.01\times$ (canonical)} & \RB{1.02} & \RB{0.60} & \RB{11.0} & \RB{0.040 [0.032, 0.049]} \\
\RB{Gait, cohort 1} & \RB{$1\times$} & \RB{30.0} & \RB{19.1} & \RB{15.0} & \RB{1.02 [0.76, 1.35]} \\
\midrule
\RB{Gait, cohort 2} & \RB{$0.01\times$ (canonical)} & \RB{3.49} & \RB{2.45} & \RB{4.99} & \RB{0.069 [0.053, 0.085]} \\
\RB{Gait, cohort 2} & \RB{$0.1\times$} & \RB{16.4} & \RB{7.62} & \RB{4.75} & \RB{0.459 [0.381, 0.535]} \\
\RB{Gait, cohort 2} & \RB{$1\times$} & \RB{46.7} & \RB{19.2} & \RB{5.14} & \RB{1.13 [0.95, 1.33]} \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
```

## Learned Variance versus Recurrence

### 72. Table~ tab:variance crosses the two components of the model. The fixed…

FIND:
```latex
Table~\ref{tab:variance} crosses the two components of the model. The fixed-variance runs freeze $\boldsymbol{\sigma}$ at 1 for all 30 epochs and change nothing else. With per-epoch seeding, freezing $\boldsymbol{\sigma}$ for 30 or for 15 epochs gives identical training and validation errors over the first 15 epochs, so the two settings differ only in the updates of $\boldsymbol{\sigma}$. Contrasts use the inference of \S\ref{sec:inference}, with Holm correction over the probes of each dataset.
```

REPLACE WITH:
```latex
\RC{Table~\ref{tab:variance} crosses the two components of the model. The fixed-variance runs freeze $\boldsymbol{\sigma}$ at 1 for all 30 epochs and change nothing else. With per-epoch seeding, freezing $\boldsymbol{\sigma}$ for 30 or for 15 epochs gives identical training and validation errors over the first 15 epochs, so the two settings differ only in the updates of $\boldsymbol{\sigma}$. Contrasts use the inference of \S\ref{sec:inference}, with Holm correction over the probes of each dataset.}
```

### 73. table [H] Learned or fixed ( =1 ) variance crossed with recurrence ( W…

FIND:
```latex
\begin{table}[H]
\caption{Learned or fixed ($\sigma=1$) variance crossed with recurrence ($\mathbf{W}'$ multiplier $\times0.01$) or none ($\mathbf{W}'=0$); means over the ten splits of each dataset. Reach columns give probe $R^2$ and the median per-channel reconstruction $R^2$; gait columns give walking-speed accuracy. The fixed-variance runs reuse the learning rates of the learned-variance models, which favours the learned variance in reconstruction (the fixed-variance model of \S\ref{sec:modelcomp}, with its own learning rate, reaches a median $R^2$ of 0.57).}
\label{tab:variance}
\begin{center}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & & \multicolumn{4}{c}{Reach} & \multicolumn{2}{c}{Cohort 1} & \multicolumn{2}{c}{Cohort 2} \\
Variance & $\mathbf{W}'$ & Progress & Reach trend & Joint speed & Median $R^2$ & Linear & Random forest & Linear & Random forest \\
\midrule
learned & $\times0.01$ & 0.786 & 0.365 & 0.790 & 0.608 & 0.496 & 0.542 & 0.554 & 0.602 \\
learned & $0$ & 0.779 & 0.376 & 0.825 & 0.615 & 0.470 & 0.515 & 0.518 & 0.591 \\
fixed ($\sigma=1$) & $\times0.01$ & 0.751 & 0.411 & 0.915 & 0.423 & 0.532 & 0.508 & 0.520 & 0.461 \\
fixed ($\sigma=1$) & $0$ & 0.743 & 0.399 & 0.909 & 0.415 & 0.518 & 0.514 & 0.501 & 0.492 \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[H]
\caption{\RC{Learned or fixed ($\sigma=1$) variance crossed with recurrence ($\mathbf{W}'$ multiplier $\times0.01$) or none ($\mathbf{W}'=0$); means over the ten splits of each dataset. Reach columns give probe $R^2$ and the median per-channel reconstruction $R^2$; gait columns give walking-speed accuracy. The fixed-variance runs reuse the learning rates of the learned-variance models, which favours the learned variance in reconstruction (the fixed-variance model of \S\ref{sec:modelcomp}, with its own learning rate, reaches a median $R^2$ of 0.57).}}
\label{tab:variance}
\begin{center}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & & \multicolumn{4}{c}{\RC{Reach}} & \multicolumn{2}{c}{\RC{Cohort 1}} & \multicolumn{2}{c}{\RC{Cohort 2}} \\
\RC{Variance} & \RC{$\mathbf{W}'$} & \RC{Progress} & \RC{Reach trend} & \RC{Joint speed} & \RC{Median $R^2$} & \RC{Linear} & \RC{Random forest} & \RC{Linear} & \RC{Random forest} \\
\midrule
\RC{learned} & \RC{$\times0.01$} & \RC{0.786} & \RC{0.365} & \RC{0.790} & \RC{0.608} & \RC{0.496} & \RC{0.542} & \RC{0.554} & \RC{0.602} \\
\RC{learned} & \RC{$0$} & \RC{0.779} & \RC{0.376} & \RC{0.825} & \RC{0.615} & \RC{0.470} & \RC{0.515} & \RC{0.518} & \RC{0.591} \\
\RC{fixed ($\sigma=1$)} & \RC{$\times0.01$} & \RC{0.751} & \RC{0.411} & \RC{0.915} & \RC{0.423} & \RC{0.532} & \RC{0.508} & \RC{0.520} & \RC{0.461} \\
\RC{fixed ($\sigma=1$)} & \RC{$0$} & \RC{0.743} & \RC{0.399} & \RC{0.909} & \RC{0.415} & \RC{0.518} & \RC{0.514} & \RC{0.501} & \RC{0.492} \\
\bottomrule
\end{tabular}}
\end{center}
\end{table}
```

## Training Objective and Gradient Verification

### 74. For a window v _ 1:T , the RTRBM factorizes the likelihood as p( v _ 1…

FIND:
```latex
For a window $\mathbf{v}_{1:T}$, the RTRBM factorizes the likelihood as $p(\mathbf{v}_{1:T}) = \prod_{t=1}^{T} p(\mathbf{v}_t \mid \hat{\mathbf{h}}_{t-1})$, where $\hat{\mathbf{h}}_0 = \mathbf{h}_0$ and $\hat{\mathbf{h}}_t = \sigma\big(\tilde{\mathbf{b}}_t + \mathbf{W}^{\top}(\mathbf{v}_t/\boldsymbol{\sigma}^2)\big)$ is a deterministic function of the data and the parameters $\theta$. Each factor is a Gaussian RBM with hidden bias $\tilde{\mathbf{b}}_t$ (Eq.~\ref{eq:rtrbm_bias}), $p(\mathbf{v}_t \mid \hat{\mathbf{h}}_{t-1}) = \exp\big(-F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1})\big)/Z(\hat{\mathbf{h}}_{t-1})$, with free energy
\begin{equation}
F(\mathbf{v};\hat{\mathbf{h}}_{t-1}) = \sum_i \frac{(v_i - a_i)^2}{2\sigma_i^2} - \sum_j \log\Big(1 + \exp\big(\tilde{b}_{t,j} + \textstyle\sum_i W_{ij} v_i/\sigma_i^2\big)\Big).
\label{eq:free_energy}
\end{equation}
The training objective is the negative log-likelihood $\mathcal{L}(\theta) = \sum_t \big[F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) + \log Z(\hat{\mathbf{h}}_{t-1})\big]$. Because $\nabla_\theta \log Z(\hat{\mathbf{h}}_{t-1}) = -\mathbb{E}_{\mathbf{v}\sim p(\cdot\mid\hat{\mathbf{h}}_{t-1})}\big[\nabla_\theta F(\mathbf{v};\hat{\mathbf{h}}_{t-1})\big]$,
\begin{equation}
\nabla_\theta \mathcal{L} = \sum_{t=1}^{T} \Big( \nabla_\theta F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) - \mathbb{E}_{\mathbf{v}\sim p(\cdot\mid\hat{\mathbf{h}}_{t-1})}\big[\nabla_\theta F(\mathbf{v};\hat{\mathbf{h}}_{t-1})\big] \Big),
\label{eq:nll_grad}
\end{equation}
where $\nabla_\theta$ is the total derivative, including the path through $\hat{\mathbf{h}}_{t-1}$ (backpropagation through time). The code minimizes the surrogate $C(\theta) = \sum_t \big[F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) - F(\tilde{\mathbf{v}}_t;\hat{\mathbf{h}}_{t-1})\big]$ with the negative sample $\tilde{\mathbf{v}}_t$ held fixed (stop-gradient). If $\tilde{\mathbf{v}}_t$ is an exact draw from $p(\cdot\mid\hat{\mathbf{h}}_{t-1})$, $\nabla_\theta C$ is an unbiased estimate of Eq.~\ref{eq:nll_grad}; CD-1 replaces the exact draw by one Gibbs step started at $\mathbf{v}_t$ (\S\ref{sec:training}). The Bernoulli model has the same structure with the Bernoulli free energy.
```

REPLACE WITH:
```latex
\RC{For a window $\mathbf{v}_{1:T}$, the RTRBM factorizes the likelihood as $p(\mathbf{v}_{1:T}) = \prod_{t=1}^{T} p(\mathbf{v}_t \mid \hat{\mathbf{h}}_{t-1})$, where $\hat{\mathbf{h}}_0 = \mathbf{h}_0$ and $\hat{\mathbf{h}}_t = \sigma\big(\tilde{\mathbf{b}}_t + \mathbf{W}^{\top}(\mathbf{v}_t/\boldsymbol{\sigma}^2)\big)$ is a deterministic function of the data and the parameters $\theta$. Each factor is a Gaussian RBM with hidden bias $\tilde{\mathbf{b}}_t$ (Eq.~\ref{eq:rtrbm_bias}), $p(\mathbf{v}_t \mid \hat{\mathbf{h}}_{t-1}) = \exp\big(-F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1})\big)/Z(\hat{\mathbf{h}}_{t-1})$, with free energy}
\begin{equation}\color{revC}
F(\mathbf{v};\hat{\mathbf{h}}_{t-1}) = \sum_i \frac{(v_i - a_i)^2}{2\sigma_i^2} - \sum_j \log\Big(1 + \exp\big(\tilde{b}_{t,j} + \textstyle\sum_i W_{ij} v_i/\sigma_i^2\big)\Big).
\label{eq:free_energy}
\end{equation}
\RC{The training objective is the negative log-likelihood $\mathcal{L}(\theta) = \sum_t \big[F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) + \log Z(\hat{\mathbf{h}}_{t-1})\big]$. Because $\nabla_\theta \log Z(\hat{\mathbf{h}}_{t-1}) = -\mathbb{E}_{\mathbf{v}\sim p(\cdot\mid\hat{\mathbf{h}}_{t-1})}\big[\nabla_\theta F(\mathbf{v};\hat{\mathbf{h}}_{t-1})\big]$,}
\begin{equation}\color{revC}
\nabla_\theta \mathcal{L} = \sum_{t=1}^{T} \Big( \nabla_\theta F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) - \mathbb{E}_{\mathbf{v}\sim p(\cdot\mid\hat{\mathbf{h}}_{t-1})}\big[\nabla_\theta F(\mathbf{v};\hat{\mathbf{h}}_{t-1})\big] \Big),
\label{eq:nll_grad}
\end{equation}
\RC{where $\nabla_\theta$ is the total derivative, including the path through $\hat{\mathbf{h}}_{t-1}$ (backpropagation through time). The code minimizes the surrogate $C(\theta) = \sum_t \big[F(\mathbf{v}_t;\hat{\mathbf{h}}_{t-1}) - F(\tilde{\mathbf{v}}_t;\hat{\mathbf{h}}_{t-1})\big]$ with the negative sample $\tilde{\mathbf{v}}_t$ held fixed (stop-gradient). If $\tilde{\mathbf{v}}_t$ is an exact draw from $p(\cdot\mid\hat{\mathbf{h}}_{t-1})$, $\nabla_\theta C$ is an unbiased estimate of Eq.~\ref{eq:nll_grad}; CD-1 replaces the exact draw by one Gibbs step started at $\mathbf{v}_t$ (\S\ref{sec:training}). The Bernoulli model has the same structure with the Bernoulli free energy.}
```

### 75. Table~ tab:verify reports the checks. For the Bernoulli model, we comp…

FIND:
```latex
Table~\ref{tab:verify} reports the checks. For the Bernoulli model, we compute the exact log-likelihood and the negative-phase expectation by enumerating all visible configurations. For the learned-variance model, we obtain $Z$ in closed form by enumerating the hidden configurations and integrating over the Gaussian visible units, and estimate the negative phase from $4\times10^5$ exact draws of $p(\mathbf{v}\mid\hat{\mathbf{h}}_{t-1})$. Exact CD-1 gradients differ from the maximum-likelihood gradient (cosine similarity 0.80 to 1.00 across the parameters of the learned-variance model), as expected from the bias of CD-1.
```

REPLACE WITH:
```latex
\RC{Table~\ref{tab:verify} reports the checks. For the Bernoulli model, we compute the exact log-likelihood and the negative-phase expectation by enumerating all visible configurations. For the learned-variance model, we obtain $Z$ in closed form by enumerating the hidden configurations and integrating over the Gaussian visible units, and estimate the negative phase from $4\times10^5$ exact draws of $p(\mathbf{v}\mid\hat{\mathbf{h}}_{t-1})$. Exact CD-1 gradients differ from the maximum-likelihood gradient (cosine similarity 0.80 to 1.00 across the parameters of the learned-variance model), as expected from the bias of CD-1.}
```

### 76. table [H] Gradient checks on enumerable models (double precision). Dif…

FIND:
```latex
\begin{table}[H]
\caption{Gradient checks on enumerable models (double precision). Differences are maximum absolute differences over all entries of all parameter tensors; cosine is the smallest cosine similarity over the parameter tensors. Rows marked (MC) compare an average over sampled draws with an exact expectation, so their differences reflect sampling error.}
\label{tab:verify}
\begin{center}
\small
\begin{tabular}{p{0.56\linewidth}p{0.38\linewidth}}
\toprule
Check & Result \\
\midrule
\multicolumn{2}{l}{\textit{Bernoulli RTRBM, $n_v=n_h=3$, $T=4$}} \\
Training-objective gradient with the exact negative phase vs.\ exact log-likelihood gradient & difference $4.4\times10^{-16}$ \\
Mean of sampled CD-1 gradients (code path) vs.\ exact CD-1 expectation (MC) & cosine 1.0000, difference 0.006 \\
\midrule
\multicolumn{2}{l}{\textit{Learned-variance RTRBM, $n_v=n_h=4$, $T=4$}} \\
Free energy computed by the class vs.\ brute-force enumeration & difference $2.2\times10^{-10}$ \\
$p(\mathbf{h}\mid\mathbf{v})$ and mean of $p(\mathbf{v}\mid\mathbf{h})$ from the class vs.\ from the joint energy & differences $3.0\times10^{-11}$, $2.2\times10^{-16}$ \\
Training-objective gradient with $4\times10^5$ exact negative draws vs.\ exact log-likelihood gradient (MC) & cosine 1.00000, difference 0.008 (largest entry 25.1) \\
CD-1 code path vs.\ an independent CD-1 implementation, $4\times10^5$ draws (MC) & cosine 1.00000, difference 0.025 (largest entry 9.2) \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[H]
\caption{\RC{Gradient checks on enumerable models (double precision). Differences are maximum absolute differences over all entries of all parameter tensors; cosine is the smallest cosine similarity over the parameter tensors. Rows marked (MC) compare an average over sampled draws with an exact expectation, so their differences reflect sampling error.}}
\label{tab:verify}
\begin{center}
\small
\begin{tabular}{p{0.56\linewidth}p{0.38\linewidth}}
\toprule
\RC{Check} & \RC{Result} \\
\midrule
\multicolumn{2}{l}{\RC{\textit{Bernoulli RTRBM, $n_v=n_h=3$, $T=4$}}} \\
\RC{Training-objective gradient with the exact negative phase vs.\ exact log-likelihood gradient} & \RC{difference $4.4\times10^{-16}$} \\
\RC{Mean of sampled CD-1 gradients (code path) vs.\ exact CD-1 expectation (MC)} & \RC{cosine 1.0000, difference 0.006} \\
\midrule
\multicolumn{2}{l}{\RC{\textit{Learned-variance RTRBM, $n_v=n_h=4$, $T=4$}}} \\
\RC{Free energy computed by the class vs.\ brute-force enumeration} & \RC{difference $2.2\times10^{-10}$} \\
\RC{$p(\mathbf{h}\mid\mathbf{v})$ and mean of $p(\mathbf{v}\mid\mathbf{h})$ from the class vs.\ from the joint energy} & \RC{differences $3.0\times10^{-11}$, $2.2\times10^{-16}$} \\
\RC{Training-objective gradient with $4\times10^5$ exact negative draws vs.\ exact log-likelihood gradient (MC)} & \RC{cosine 1.00000, difference 0.008 (largest entry 25.1)} \\
\RC{CD-1 code path vs.\ an independent CD-1 implementation, $4\times10^5$ draws (MC)} & \RC{cosine 1.00000, difference 0.025 (largest entry 9.2)} \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
```

## Experimental Configuration

### 77. Table~ tab:config lists the configuration of every model, dataset and …

FIND:
```latex
Table~\ref{tab:config} lists the configuration of every model, dataset and readout.
```

REPLACE WITH:
```latex
\RC{Table~\ref{tab:config} lists the configuration of every model, dataset and readout.}
```

### 78. table [H] Experimental configuration. tab:config center tabular p 0.24…

FIND:
```latex
\begin{table}[H]
\caption{Experimental configuration.}
\label{tab:config}
\begin{center}
\small
\begin{tabular}{p{0.24\linewidth}p{0.70\linewidth}}
\toprule
Reach data & \texttt{myoArmReachFixed-v0}, 100 episodes of 151 steps, 80 channels; windows $T=20$, stride 1; 70/15/15 episodes; seeds 1--10 \\
Gait data & Cohort~1, 57 subjects, 66 channels, 60\,Hz, 70/15/15 subjects, splits 11--20; cohort~2, 14 subjects, 18 channels, 60\,Hz, 10/2/2 subjects, splits 1--10; non-overlapping windows $T=30$ \\
Scaling & Per-channel standardization fit on the training units (min--max scaling for the Bernoulli model) \\
RTRBM & $n_h=64$; $\mathbf{W},\mathbf{W}'\sim\mathcal{N}(0,0.01^2)$, $\mathbf{a},\mathbf{b},\mathbf{h}_0=\mathbf{0}$, $\boldsymbol{\sigma}=\mathbf{1}$; SGD without momentum or weight decay, batch 32, 30 epochs, $\boldsymbol{\sigma}$ frozen for epochs 1--15; CD-1 with a sampled negative particle; global gradient-norm clipping at 1.0; $\sigma_i$ clamped to $[0.1, 10]$; embedding is the time mean of the hidden probabilities \\
RTRBM learning rates & Reach 1.0 (learned variance), 0.3 (fixed variance), 0.1 (Bernoulli); gait 0.1 (cohort~1), 0.3 (cohort~2); $\mathbf{W}'$ and $\mathbf{h}_0$ multiplier 0.01 (canonical) or 1 (secondary gait model); $\mathbf{W}'=0$ models keep $\mathbf{W}'$ at zero and frozen \\
Baselines & Window PCA, 64 components on the flattened window; frame-wise PCA, $\min(64, n_v)$ components per frame, time mean; frame-wise autoencoder $n_v$--64--$n_v$ with a tanh code, time mean; causal GRU autoencoder with 64 units and a linear readout, time mean of the states; autoencoders trained with Adam, learning rate $10^{-3}$, batch 32, 30 epochs, squared error; summary statistics, per-channel mean, standard deviation, minimum and maximum \\
Readouts & $k$-means with $k=10$ and 20 restarts; reach probes are ridge regressions (penalty 1.0); gait probes are logistic regression ($C=1$) and a random forest (40 trees, fit on every fourth training window); all on standardized embeddings \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
```

REPLACE WITH:
```latex
\begin{table}[H]
\caption{\RC{Experimental configuration.}}
\label{tab:config}
\begin{center}
\small
\begin{tabular}{p{0.24\linewidth}p{0.70\linewidth}}
\toprule
\RC{Reach data} & \RC{\texttt{myoArmReachFixed-v0}, 100 episodes of 151 steps, 80 channels; windows $T=20$, stride 1; 70/15/15 episodes; seeds 1--10} \\
\RC{Gait data} & \RC{Cohort~1, 57 subjects, 66 channels, 60\,Hz, 70/15/15 subjects, splits 11--20; cohort~2, 14 subjects, 18 channels, 60\,Hz, 10/2/2 subjects, splits 1--10; non-overlapping windows $T=30$} \\
\RC{Scaling} & \RC{Per-channel standardization fit on the training units (min--max scaling for the Bernoulli model)} \\
\RC{RTRBM} & \RC{$n_h=64$; $\mathbf{W},\mathbf{W}'\sim\mathcal{N}(0,0.01^2)$, $\mathbf{a},\mathbf{b},\mathbf{h}_0=\mathbf{0}$, $\boldsymbol{\sigma}=\mathbf{1}$; SGD without momentum or weight decay, batch 32, 30 epochs, $\boldsymbol{\sigma}$ frozen for epochs 1--15; CD-1 with a sampled negative particle; global gradient-norm clipping at 1.0; $\sigma_i$ clamped to $[0.1, 10]$; embedding is the time mean of the hidden probabilities} \\
\RC{RTRBM learning rates} & \RC{Reach 1.0 (learned variance), 0.3 (fixed variance), 0.1 (Bernoulli); gait 0.1 (cohort~1), 0.3 (cohort~2); $\mathbf{W}'$ and $\mathbf{h}_0$ multiplier 0.01 (canonical) or 1 (secondary gait model); $\mathbf{W}'=0$ models keep $\mathbf{W}'$ at zero and frozen} \\
\RC{Baselines} & \RC{Window PCA, 64 components on the flattened window; frame-wise PCA, $\min(64, n_v)$ components per frame, time mean; frame-wise autoencoder $n_v$--64--$n_v$ with a tanh code, time mean; causal GRU autoencoder with 64 units and a linear readout, time mean of the states; autoencoders trained with Adam, learning rate $10^{-3}$, batch 32, 30 epochs, squared error; summary statistics, per-channel mean, standard deviation, minimum and maximum} \\
\RC{Readouts} & \RC{$k$-means with $k=10$ and 20 restarts; reach probes are ridge regressions (penalty 1.0); gait probes are logistic regression ($C=1$) and a random forest (40 trees, fit on every fourth training window); all on standardized embeddings} \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
```
