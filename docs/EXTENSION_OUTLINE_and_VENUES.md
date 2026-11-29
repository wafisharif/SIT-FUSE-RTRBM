# RTRBM/RTDBN: TMLR Paper, Planned Extension, and Venue Options

Prepared for the follow-up with Nick. Items marked (verify) were not confirmed from a primary source or from the files.

## 1. Summary

The TMLR paper (#13442) is the methods-and-evaluation paper: it introduces the Recurrent Temporal RBM and Recurrent Temporal DBN (RTRBM/RTDBN) as unsupervised encoders for biomechanical movement sequences, with a learned-variance Gaussian visible layer, and evaluates them carefully, including negative and mixed results. The extension should not repeat that. Its purpose is to use the trained encoders to answer biomechanics questions the TMLR paper does not address: whether unsupervised embeddings separate terrain-induced gait changes, whether free energy flags abnormal movement, and whether the learned clusters can be interpreted in terms of joints and gait phases. The TMLR paper is cited for the model and training procedure and is not re-derived.

## 2. What the TMLR paper covers (do not repeat)

- **Models:** RTRBM with Bernoulli and Gaussian visibles, RTVarianceGaussianRBM (learned per-feature sigma, clamp [0.1, 10], sigma frozen for the first 15 of 30 epochs), and layer-wise stacked RTDBN with mean-pooled embeddings. CD-1, BPTT, gradient clipping at 1.0.
- **Correctness:** exact maximum-likelihood gradient audits on small models; unit tests.
- **Data:** MyoSuite reach and walk simulation; real gait from two cohorts (PhysioNet, 57 subjects, 60 Hz; Bailey 2021, 14 subjects).
- **Controls and baselines:** W' = 0 recurrence ablation, gated and CRBM-style variants, PCA, autoencoder, LSTM and GRU autoencoders, and a summary-statistics baseline. Linear and random-forest probes with paired bootstrap CIs and Holm correction.
- **Honest findings:** recurrence helps in gait cohort 1 (RF accuracy drop 0.062, 95% CI [+0.046, +0.078]) and is not distinguishable from zero in cohort 2 (0.019, CI [-0.017, +0.061]); a summary-statistics baseline is competitive on gait, so claims were narrowed.
- **SIT-FUSE integration:** temporal dataset, RTDBN encoder, IIC head study, TimeSHAP wiring.

## 3. What the extension adds, and the hope behind it

The hope is a paper a biomechanics or computational-biology reader would want, where the model is the tool and the finding is about movement. What it would provide:

1. **A biological result the TMLR paper cannot give.** Whether unsupervised temporal embeddings recover meaningful changes in gait across conditions (terrain from the dataset note: rough, hilly, stair).
2. **A use case for the generative side.** Free-energy-based anomaly detection is something an RBM offers that an autoencoder does not; the extension tests whether it works on real gait with proper controls.
3. **Interpretability.** Cluster labels tied to joints and gait phase, with TimeSHAP attributions, so results are readable by non-ML researchers.
4. **Stronger evidence than the TMLR paper alone.** A third data source (CMU Mocap, if time allows) and the robustness controls (hyperparameters, ARI same-model control).
5. **A path toward the original plan:** the open-source SIT-FUSE tool used for a real analysis, with documentation.

## 4. Mapping: TMLR paper to extension

| Topic | TMLR paper | Extension |
|---|---|---|
| Model description | Full derivation, training, audits | One short section; cite TMLR |
| Data | Sim reach/walk; two gait cohorts | Add terrain environments; optionally CMU Mocap |
| Main question | Do the encoders produce useful embeddings vs. baselines? | Do embeddings and free energy reveal biomechanical structure? |
| Evaluation | Probes, clustering, ablations, bootstrap CIs | Terrain separation, anomaly detection, cluster interpretation |
| Negative results | Reported (W'=0 in cohort 2, summary-stats baseline) | Carried forward as stated limits, not re-argued |
| SIT-FUSE | Integration described | Used as the analysis pipeline |
| Code | Anonymized supplementary ZIP | Public repo and docs after review |

## 5. Outline of the extended paper

1. **Introduction:** unsupervised structure-finding in movement data; gap; summary of contributions; relationship to the TMLR paper (cited, not repeated).
2. **Background and model (brief):** RTRBM, learned-variance Gaussian, RTDBN; pointer to TMLR for details.
3. **Data:** simulated (reach, walk, terrain variants) and real gait; preprocessing, windowing, splits by subject or trajectory.
4. **Experiments:**
   - 4.1 Terrain generalization: do embeddings separate terrain conditions without labels?
   - 4.2 Free-energy anomaly detection on real gait, with baselines.
   - 4.3 Robustness: hyperparameters, ARI same-model control, seeds.
   - 4.4 Interpretation: cluster labels by joint and gait phase, TimeSHAP.
   - 4.5 (optional) External validation on CMU Mocap.
5. **Discussion:** what the embeddings capture; where recurrence helps or does not (consistent with the TMLR findings); limits.
6. **Conclusion, data and code availability, ethics statement for human data.**

## 6. Rules for staying distinct from the TMLR paper

- Cite the TMLR paper (and the preprint, if posted) for the model and training; do not reuse its text or its main figures and tables.
- State in the cover letter or submission form which results are new.
- Do not present TMLR results as new contributions here.
- Read the target journal's prior-publication and preprint policy before submitting.

## 7. Venue options (PLOS charges an APC)

**PLOS Computational Biology:** the list price for a research article is $3,165 on PLOS's fee page (a mirrored older page lists $2,100, so ignore that). PLOS has institutional deals and fee-assistance programs, but I only found Research4Life Group A country eligibility, which does not apply here. Ask PLOS directly whether any waiver applies (verify).

| Venue | Cost to publish (as found) | Fit | Notes |
|---|---|---|---|
| Journal of Biomechanics (Elsevier) | Hybrid: subscription route has no fee; OA fee listed at $3,000 on a mirrored page (verify on Elsevier) | Good for gait and terrain results | Subscription route avoids an APC |
| Journal of Neural Engineering (IOP) | Hybrid: optional APC, green OA otherwise; current figure not found (verify) | Good for neural-style models and sensors | Free route exists with a delay |
| IEEE JBHI | Hybrid: traditional submission has no OA fee; OA $2,345 on EMBS page; page charges after page 8 | Health informatics, sensor data | Check page charges |
| IEEE TNSRE | Gold OA: $2,160 standard APC (EMBS members 20% off) | Rehabilitation and movement | Fee is mandatory |
| J. NeuroEngineering and Rehabilitation | APC £2,590 / $3,690 / €2,990 | Gait and rehabilitation | Mandatory OA |
| Gait & Posture (Elsevier) | About $3,240 for OA per an aggregator (unverified) | Direct gait fit | Likely hybrid like J. Biomechanics (verify) |
| TMLR (already used) | None | Methods | Cannot reuse for the same work |
| JMLR | No author fee (verify) | Methods | Would overlap with TMLR; probably not |
| arXiv preprint | Free | Visibility only | Not peer review |

Not checked: Neural Computation, Biological Cybernetics, Frontiers, Scientific Reports, PLOS ONE, ML or biomedical workshops, and the IEEE EMBC conference. Fees and policies for these need a primary-source check.

**Reading of the options:** if cost matters most, the free-route hybrids (Journal of Biomechanics, Journal of Neural Engineering, IEEE JBHI traditional) keep fees at zero but limit reader access; they are probably the best fit for a biomechanics-focused paper. If open access matters, the realistic range is about $2,100 to $3,700, and PLOS is at the upper-middle end. Whether PLOS's computational-biology scope fits a gait result is a question for Nick, since PLOS wants a biological finding and the terrain and anomaly results would need to carry that.

## 8. Questions for Nick

1. Which extension experiments (terrain, anomaly, interpretation, CMU Mocap) do we commit to?
2. Is open access required, or is a subscription route acceptable to avoid the fee?
3. Which venue should be primary, and is PLOS still worth the fee?
4. Is there JPL or other funding that could cover an APC?
5. Preprint timing relative to the extension.

## Sources

- [PLOS fees page](https://plos.org/publish/fees)
- [JNER about page](https://jneuroengrehab.biomedcentral.com/about)
- [IEEE TNSRE submission guidelines](https://www.embs.org/tnsre/for-authors/submission-guidelines/)
- [IEEE JBHI submission page](https://embs.org/jbhi/prepare-and-submit-your-manuscript)
- [Journal of Neural Engineering publisher page](https://publishingsupport.iopscience.iop.org/journals/journal-of-neural-engineering/about-journal-neural-engineering/)
- [2026 IEEE APC table](https://jumper.ncue.edu.tw/file/downloadFile/2026%20IEEE%20Publication's%20APCs_Fully&Hybrid%20OA-2025.12.pdf)
