# Meeting script: Nick (Oct 19)

Sources: original work plan (roadmap, deliverables), design note, dataset note, current repo state. Items marked (verify) are ones I could not confirm from the files.

## 1. Opening (30 sec)

"TMLR is submitted (#13442). I picked Action Editor recommendations. I want to use today to (a) show you where we are against the original plan, (b) decide what I do next for PLOS, and (c) ask whether we post an arXiv preprint."

## 2. Where we are vs. the original plan

| Original plan item | Status |
|---|---|
| RTRBM + Gaussian visible in Learnergy, (batch, time, n_visible), CD + BPTT, fit/forward/reconstruct/sample | Done. Merged in your fork; sample() ported; exact-ML gradient audits pass |
| Stack into RTDBN | Done, multi-layer fit + sampling |
| Integrate into SIT-FUSE encoders + IIC heads | Done (SFTemporalDataset, rtdbn_pl, rtdbn_dc, xai/TimeSHAP wiring); IIC head study run (10 seeds x 9 inputs) |
| Toy-data tests, then real biomechanical data | Done: MyoSuite reach + walk, then real gait (PhysioNet 57 subjects, Bailey 14 subjects) |
| Tests + docs | Tests done (108 pass). SIT-FUSE user-guide has no RTDBN page yet (verify on your fork) |
| Short final report + slide deck | Not done |
| "Decide next steps (publication)" | TMLR submitted; PLOS and arXiv pending |
| Dataset note "future envs": myoLegRough/Hilly/StairTerrainWalk | Not done |
| Dataset note "path to real data": CMU Mocap or PhysioNet | PhysioNet done; CMU Mocap not done |

Headline results to say out loud:
- Learned-variance RTRBM fixes the fixed-variance failure (MSE 1470 vs 415 to 67 in the early runs).
- Honest negatives: W'=0 control shows recurrence helps in gait cohort 1 (RF accuracy drop 0.062, CI [+0.046, +0.078]) but is not distinguishable from zero in cohort 2 (0.019, CI [-0.017, +0.061]). A summary-statistics baseline is competitive on gait, so claims were narrowed.

## 3. Decisions I want from Nick

These were open in the design note; confirm they are the final answers so the PLOS draft matches:
1. RTDBN training: layer-wise (current) vs joint BPTT.
2. Learned vs fixed variance: we use learned per-feature sigma with a two-phase freeze (15 + 15 epochs).
3. Fixed-length windows (no padding) with episode boundaries preserved.
4. Normalization: global scaling vs per-batch; we use StandardScaler.

## 4. What I can do next (technical), for PLOS

PLOS Comp Bio wants a biology/biomechanics story, not another ML-method paper, and the TMLR paper must be cited and clearly differentiated. Proposed menu, in the order I would do it:

1. **Terrain generalization (from the dataset note).** Run myoLegRough/Hilly/StairTerrainWalk. Question: do embeddings separate terrain-induced gait changes without labels? This is the original "future environments" plan and gives PLOS a new, biologically meaningful result.
2. **Free-energy anomaly detection on real gait.** Hyperparameter robustness, ARI same-model control, anomaly/free-energy evaluation (my open task #176). Fits the "flag anomalous movement segments" evaluation from the plan.
3. **Interpretability for biomechanics.** Per-cluster kinematic labels plus TimeSHAP attributions on real gait, so clusters map to joints and gait phases.
4. **Second real dataset (CMU Mocap)** as an external validation of sim-to-real and cross-cohort claims.
5. **Clean-up of stale items:** refresh the IMU and 1000-episode reruns and IIC count verification (#175). Study E (Bailey cohort) is already in the TMLR paper, so I will close that task unless you want a separate PLOS-only run.
6. **Deliverables still owed from the plan:** SIT-FUSE docs page for RTDBN, and the short final report/slide deck.

Ask: "Which of 1-4 do you want in PLOS? I would do 1 and 2 first; 3 is cheap since the code exists."

## 5. arXiv preprint: questions for Nick

- Is a preprint OK with you as co-author? Author line planned: Wafi Sharif (Queens High School for the Sciences) and Nicholas LaHaye (NASA JPL).
- Does your JPL affiliation need internal review or clearance before it goes on arXiv? (Please check before I post.)
- Category plan: cs.LG primary; stat.ML and eess.SP as cross-lists. OK?
- arXiv endorsement status: my August requests got no answer (code 4AR46T). Could you endorse me, or do you know an endorser? (verify whether anyone responded)
- TMLR allows preprints under double-blind review; I will use the TMLR preprint style and not mention the submission number.
- Timing: post now, or wait for the first TMLR reviews?
- PLOS: PLOS accepts preprints, but the TMLR paper must be disclosed and cited, and the PLOS paper must have substantial new content. Do you agree with the terrain + anomaly + interpretability angle?

## 6. Housekeeping

- Recommendation letter: ask if he is willing (open task #86), and when he would need details.
- Bailey 2021 licence/ethics for dataset redistribution is unverified; I will not claim it in the PLOS draft unless confirmed.
- Meeting cadence for the next few weeks.

## 7. Closing recap (say back to him)

"So: preprint yes/no and clearance, PLOS scope = items you pick from 1-4, I start on terrain + anomaly this week, and I owe a docs page and a short report."
