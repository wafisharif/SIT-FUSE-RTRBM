# Full Meeting Script: Wafi and Nick (Oct 19)

Format: **Say** = what you say. *Ask* = a question to put to Nick, then pause and take notes. Bracketed items are things to fill in or confirm live. Total target: 30 to 40 minutes.

Agenda (say this first): 1. Status vs. original plan. 2. Decisions to confirm. 3. Next technical work for PLOS. 4. arXiv preprint. 5. Housekeeping. 6. Recap.

---

## 1. Opening (2 min)

**Say:** "Thanks for meeting. Quick update: the TMLR paper is submitted as #13442 and I selected Action Editor recommendations. I'd like to use today for five things: show where we are against the plan you wrote in the summer, confirm a few design decisions so the next paper is consistent, pick what I work on for PLOS, ask about posting an arXiv preprint, and cover a couple of housekeeping items."

---

## 2. Status against the original plan (7 min)

**Say:** "Your plan had two tracks. Track 1 was RTRBM and RTDBN in Learnergy. That is done: Bernoulli and Gaussian visibles, input shaped (batch, time, n_visible), contrastive divergence with backprop through time, fit, forward, reconstruct and sample, and stacking into an RTDBN. I also ran gradient audits against exact maximum likelihood, and the test suite passes.

Track 2 was SIT-FUSE integration. That is done too: the temporal dataset, the RTDBN encoder, the connection to the IIC heads, and TimeSHAP wiring for explanations. I ran an IIC-head study over 10 seeds and 9 input settings.

For data, we followed the dataset note: MyoSuite reach and walk first, then real human gait. The real data is two cohorts: PhysioNet with 57 subjects and the Bailey 2021 dataset with 14 subjects."

**Say (results, including the negatives):** "The main model result is that learned per-feature variance fixes the fixed-variance Gaussian failure. Early on, fixed-variance MSE was 1470, and the learned-variance model went from 415 down to 67 and reconstructed all channels.

On the honest side: the W-prime-equals-zero control shows recurrence helps in gait cohort 1. Random-forest accuracy drops by 0.062 without it, confidence interval 0.046 to 0.078. In cohort 2 the drop is 0.019 with an interval from minus 0.017 to plus 0.061, so I can't distinguish it from zero. I also added a summary-statistics baseline, and it is competitive on gait, so I narrowed the claims in the paper everywhere instead of keeping the stronger version."

*Ask:* "Are you comfortable with how I framed the negative and mixed results, or would you tone it up or down?"

**Say (what is still owed from the plan):** "Four things from your roadmap are not done. One, the SIT-FUSE documentation page for RTDBN. I did not find RTDBN in the user guide in my local copy, so I need to check your fork. Two, the short final report and slide deck. Three, the terrain environments from the dataset note: rough, hilly and stair walking. Four, CMU Mocap as a second real source, which the dataset note listed as an option alongside PhysioNet."

---

## 3. Design decisions to confirm (4 min)

**Say:** "The design note had open questions, and I want to confirm what we settled on so the next paper matches."

*Ask, one at a time and write down answers:*

1. "RTDBN training: I use layer-wise training. Are you happy keeping that, or do you want joint backprop through time across layers explored for the next paper?"
2. "Gaussian visible variance: I use learned per-feature sigma, clamped between 0.1 and 10, frozen for the first 15 of 30 epochs. Final?"
3. "Windows: fixed length, no padding, with episode boundaries preserved. Final?"
4. "Normalization: I use global standard scaling in preprocessing and turn off the built-in per-batch normalization. Is that the convention you want in SIT-FUSE?"

---

## 4. What I work on next, for PLOS (10 min)

**Say:** "For PLOS Computational Biology I think the paper has to be a biomechanics story, not another method paper, and it has to cite the TMLR paper and clearly add new content. Here is what I'd propose, in priority order."

**Say:**
1. "Terrain generalization. Run the rough, hilly and stair environments from the dataset note and ask whether the embeddings separate terrain-induced gait changes without labels. This is new, biologically meaningful, and was already in your plan."
2. "Anomaly detection with free energy on real gait, plus the robustness checks I haven't finished: hyperparameter robustness and an ARI control using the same model. This matches the 'flag anomalous movement segments' evaluation in the dataset note."
3. "Interpretation. Label clusters by joint and gait phase and use TimeSHAP attributions so a biomechanist can read them. The code exists, so this is cheap."
4. "CMU Mocap as external validation, if time allows."
5. "Clean-up: refresh the IMU and 1000-episode reruns and the IIC cluster count check. The Bailey cohort run is already in the TMLR paper, so I'd close that as a separate task unless you want a PLOS-only version."

*Ask:* "Which of these do you want in the PLOS paper? My suggestion is 1 and 2 first, with 3 alongside."
*Ask:* "Is PLOS still the right target, or would you prefer a different venue given the biomechanics angle?"
*Ask:* "How different does the PLOS paper need to be from TMLR in your view? I'm thinking new datasets and tasks, with the model described briefly and cited."

**Say:** "I'd also like to deliver the remaining items from your plan: the SIT-FUSE docs page and a short final report. Should I do those before or alongside the PLOS experiments?"

---

## 5. arXiv preprint (7 min)

**Say:** "I'd like to post the TMLR paper as an arXiv preprint now. TMLR allows preprints. A few things I need from you."

*Ask:*
1. "Are you OK with being listed as co-author on the preprint? I plan the author line as Wafi Sharif, Queens High School for the Sciences, and Nicholas LaHaye, NASA Jet Propulsion Laboratory."
2. "Does your JPL affiliation require internal review or clearance before anything goes on arXiv? I don't want to post until that is settled."
3. "Is the NASA JPL affiliation the right way to list you, given your move between SIG-GIS and JPL?"
4. "Categories: cs.LG primary, with stat.ML and eess.SP as cross-lists. Does that look right to you?"
5. "Endorsement: I emailed four researchers in August and [have / have not] heard back. Can you endorse me, or do you know someone who can?"
6. "Timing: post now, or wait for the first TMLR reviews?"
7. "Should I use TMLR's preprint style and leave out the submission number?" (My plan: yes.)

**Say:** "For PLOS, I understand preprints are allowed, but we'd disclose and cite the TMLR paper, and the PLOS paper needs substantial new content. I'll check the journal's current policy before submitting."

---

## 6. Housekeeping (3 min)

*Ask:* "Would you be willing to write me a recommendation letter? If yes, what do you need from me and by when?"

**Say:** "One data caveat: I haven't verified the license or ethics terms for redistributing the Bailey 2021 data, so the paper doesn't claim it. Do you know who would know, or should I contact the dataset authors?"

*Ask:* "What meeting cadence should we use for the next few weeks? Weekly worked best before."

---

## 7. Closing recap (2 min)

**Say back to him and write it down:**
"So: one, [decisions 1 to 4 confirmed as: ___]. Two, PLOS scope is [items he chose]. I start on terrain and anomaly detection this week. Three, arXiv: [yes/no], JPL clearance [needed/not needed], endorsement [him/other], timing [___]. Four, I owe you the docs page and a short report by [date]. Five, recommendation letter: [yes/no, details]. Next meeting: [date]."

---

## Notes to self

- Write answers directly under each *Ask* during the call.
- If Nick questions the mixed gait results, the key point is that I reported them honestly and narrowed the claims, rather than overstating.
- Do not promise a submission date for PLOS until the scope is agreed.
