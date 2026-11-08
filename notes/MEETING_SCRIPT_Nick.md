# Meeting script for Nick (spoken, in order)

Read it as you would say it. Parts in [brackets] are notes to you, not words to say. About 15 to 18 minutes if you read it straight through. The numbers are all from the notes in `SIT-FUSE-RTRBM/notes`; a cheat sheet of the numbers and likely questions is at the end.

---

## 1. Opening and where we are (1 min)

Hi Nick, thanks for the detailed feedback on my email. Before I go through your suggestions, I realize I never explained in detail how the dataset and the experiment are set up, and the results only make sense with that, so I'll start there. Then I'll go through what you asked for, one thing at a time, and then a few other things I tried that you should know about, including some that did not work. Two of your suggestions, the context-length test and the positions-versus-velocities test, I'll send you separately by email, since they have a lot of numbers and are easier to read than to hear. I'll try to keep it short, and please stop me anywhere.

## 2. The data and how the experiment is structured (3 min)

The data comes from a 2021 paper by Camargo and colleagues. It's an open dataset of able-bodied people walking in different conditions: on a treadmill, on level ground, up and down ramps, and up and down stairs. The people wear motion capture and IMUs, and the dataset gives joint angles over time, computed from the motion capture. For each person it also gives the gait cycle, meaning where in the step cycle the left leg is at every moment, as a percentage from zero to a hundred, starting at heel strike. That label is what I use as the ground truth for gait phase.

I first used nine people from that dataset. I resampled everything to 60 hertz, and I cut each recording into windows of 30 frames, so half a second each. Each frame is 14 joint angles. I only used the walking parts, so I excluded windows where the person was standing still, and for the phase results I also excluded windows that cross a transition between conditions, because the phase labels are less clear there.

The model is the RTRBM with the variance Gaussian visible units, 64 hidden units, trained for 30 epochs. The two models I compare differ in one thing. In one model, the recurrent weights, the connection from the previous hidden state, are trained like the other weights. In the comparison model they are set to zero and never updated. So that second model is the same network with no memory between time steps. Both are trained from scratch, not just zeroed at the end. One more detail that I found matters: the recurrent weights have to be trained at the same learning rate as the others. When I used the much smaller recurrent learning rate from the original setup, the benefit was not there.

Then the evaluation. To measure what the hidden state knows about gait phase, I take the hidden state at the last frame of the window, and fit a simple linear regression, a ridge regression, from it to the phase. Because phase is a circle, the target is the sine and cosine of the phase angle, and I report R squared averaged over those two. That regression is trained only on training people.

I don't train one model; I train ten of each, using ten different splits. In each split, of the nine people, five are used for training, two for validation, and two are held out for testing, and the people are randomly different in each split. So when I say seed, I mean a split: it changes who is in the training set and also the random initialization.

That gives me two groups of test people, and I've been calling them different things, so let me be clear. The first group I call the original test subjects: the two held-out people in each split, drawn from the nine. The second group I call the new subjects. After the first results I downloaded thirteen more people from the same dataset, who were not part of any training or tuning. I applied the same ten pairs of trained models to them without retraining or changing anything. So these thirteen people are the cleanest test of the original result.

One more habit that I should mention: before running each new analysis I write down the hypothesis and the decision rule in a notes file, so that I can't change the rule after seeing the result. The numbers I'll quote come from analyses set up that way, except where I say otherwise.

## 3. The main result (2 min)

So here's the result you saw in my email. On the original test subjects, the model with recurrence decodes phase with R squared of 0.913, versus 0.893 without. That's an improvement of 0.02. On the thirteen new subjects, it's 0.876 versus 0.846, an improvement of 0.03. The improvement was in the same direction in all ten splits, in both groups of people.

It's small, and I want to be upfront about that. But it's consistent, and the new subjects were a real replication, since the pre-registered claim held on people the models had never seen.

## 4. What you asked for, one by one (4 min)

First, did I retrain the model without recurrence, or only zero it at inference? I retrained it. The no-recurrence model has its recurrent weights set to zero before training and frozen at zero through all 30 epochs, and it's trained from scratch for each split, with the same data order and the same random starting point as the recurrent one. So it's a properly trained model without memory, not a model with something switched off.

Second, the absolute scores and improvements by subject and seed. I computed this for every combination of person and split. It's a table with 130 rows for the new subjects, thirteen people times ten splits, and 20 rows for the original subjects, where each split has two test people. I sent it with the email, and here is what it shows. On the new subjects, the recurrent model has the better R squared in 104 out of 130 combinations. By person, all thirteen are better on average, and all seven original test people are too. But it's very uneven across people. The biggest is one person, AB15, whose R squared goes from 0.67 to 0.78. A few people show almost nothing: AB18 and AB24 are essentially zero, and AB16 improved in only four of the ten splits. If I remove AB15, the average improvement on the new group drops from 0.030 to 0.023, still positive. By split it varies too, from about 0.01 to 0.06, so both the person and the training split matter, and the person matters a bit more.

Third, wrapped phase error, using the definition from the paper you sent. Because phase is circular, a prediction of 99 percent when the truth is 1 percent should count as a small error, and R squared can hide that. So I computed the angle between the predicted and the true phase, wrapped around the circle, and report the mean absolute error as a percentage of the gait cycle, which is the same quantity as the spatial mean absolute error in that paper. On the original subjects, it's 3.2 percent of the cycle with recurrence and 3.5 percent without. On the new subjects it's 3.9 versus 4.3 percent. In degrees, that's about 11.6 versus 12.7 on the original people and 14.2 versus 15.4 on the new ones. So the improvement shows up there too, in all ten splits. But it's a small amount: about one degree, roughly a third of a percent of the cycle. And the same people who improve in R squared improve in this error, and AB18 and AB24 get very slightly worse.

## 5. Harder tasks (2 min)

You suggested harder tasks. Two relevant things I've done. First, forecasting: predicting the phase a short time into the future instead of the current one. The recurrence gain persists up to about a third of a second ahead, but it does not grow with the horizon, which is what I had predicted. As a fraction of what's left to gain, it's about the same, at roughly 18 percent. Second, a cross-terrain test, where I train only on level ground and treadmill and test on ramps and stairs. On the original nine people, the recurrent model was much better, 0.62 versus 0.38, but with the multiple-comparison correction I had set up in advance it did not pass, so I treat it as a hint and not a result.

What I haven't done yet is the held-out speeds or conditions and the transitions that you suggested. I haven't started it. The plan is to train on some speeds and test on others, and to write down the decision rule first. If you have a view on whether to do speeds or transitions first, I'd like to hear it.

## 6. What did not work, and the caveats (3 min)

I'd rather you hear these from me. There are four.

One. The recurrent model does not beat simple baselines. Doing plain PCA on the 30-frame window decodes phase better than my model: 0.93 versus 0.91 on the original people, and 0.93 versus 0.88 on the new ones. That makes sense, because the window contains the motion direction directly. So the claim I can make is about what recurrence does inside this model. I can't say that this model is the best way to decode phase.

Two. The gain depends on the readout. With a nonlinear readout, a random forest, the gain shrinks to about 0.005, because a nonlinear readout can pull most of the phase information out of the memoryless model too.

Three. I tried to give recurrence more to do, by adding a term that makes the hidden state predict the next frame. It did what it was designed to do, one-step prediction error roughly halved, but phase decoding did not improve, and it was slightly worse. All four pre-registered hypotheses for that failed. So I treat it as a negative result.

Four. When I tested a simple frame-by-frame estimator, a linear model using the current posture plus its change since the last frame, it did better than the RTRBM hidden state, with R squared of 0.91 versus 0.88 on the new subjects. That change since the last frame is basically a velocity estimate, so simple velocity information is worth more here than the learned memory.

## 7. Side work you may want to know about (1 min)

Since you said novelty detection can wait, I'll keep this short. Over the last few days I built two things in the library and in SIT-FUSE: a streaming mode that processes one frame at a time and gives exactly the same output as the window version, at under a tenth of a millisecond per frame, and a novelty monitor based on free energy. The monitor detects ramps and stairs well, but a threshold set from other people's data does not carry over to a new person, so it needs calibration per person. They're finished and documented, but I'm not including them in the study and I'm not running anything more on them unless you tell me to.

## 8. Plan and questions for you (2 min)

So where this leaves us. The result is a modest, reproducible gain, positive in every split and for every group, and uneven across people. For the next steps I'd do three things. First, I'll email you the context-length and positions-versus-velocities results. Second, held-out speeds, and then transitions. Third, write it all up around an explanation of where the gain occurs.

I have three questions. One, for held-out speeds, do you prefer slow-to-fast generalization or holding out a speed in the middle? Two, should the write-up report the uneven-by-person result prominently, or as a limitation? Three, are you comfortable with leaving the baselines out of the main claim, since window PCA is better at phase?

Thanks, that's everything from my side.

---

## Cheat sheet: numbers to remember

| Item | Number |
|---|---|
| Original test subjects (2 per split, drawn from 9 people) | R² 0.913 vs 0.893, gain +0.020; wrapped error 11.6° vs 12.7° (3.2% vs 3.5% of cycle) |
| New subjects (13 people, never touched) | R² 0.876 vs 0.846, gain +0.030; wrapped error 14.2° vs 15.4° (3.9% vs 4.3% of cycle) |
| Consistency | positive in 10 of 10 splits for both metrics, both groups; 13 of 13 new and 7 of 7 original people; 104 of 130 person-split cells |
| Biggest and smallest by person | AB15 +0.114 (0.78 vs 0.67); AB18, AB24 about +0.002; AB16 positive in 4 of 10 |
| Without AB15 | +0.023 on the new group |
| Forecasting | gain +0.030 now, +0.020 at 0.33 s; about 18% of headroom |
| Cross-terrain (original people) | 0.62 vs 0.38, not significant after correction |
| Window PCA | 0.931 original, 0.926 new, better than every RBM variant |
| Random-forest readout | gain shrinks to about +0.005 |
| Prediction objective | all 4 hypotheses not supported; phase 0.869 vs 0.876 |
| Frame + difference ridge | 0.909 vs 0.878 on the new group; tie on the original group |
| Streaming | exact match, 0.086 ms per frame; state forgets start within 10–20 frames |

## Backup, only if he asks (the plan is to email these separately)

| Item | Number |
|---|---|
| Context | gain +0.010 at 3 frames, +0.020 from about frame 17, flat after |
| Velocity (new subjects) | gain 0.030 with none, 0.008 with 1 channel, about 0 with 3, −0.006 with 7; no-recurrence model rises 0.846 to 0.927; shuffled velocity keeps +0.016 |
| IMU channels (original people) | gain −0.003 |
| Hidden-state restart | restarting from the initial state matches the continuous model within about 10–20 frames; the literal reset test (reset at several points, advantage disappears and returns) is not done |

## Likely questions and short answers

**Why "seeds" and "splits" interchangeably?** Each seed is one split of the nine people into train, validation and test, plus a fresh random initialisation, so seeds change both who is in training and the model's starting point.

**Are the new subjects independent of the nine?** They are other people from the same dataset, never used for training or tuning the main models. The same 13 are used for all ten splits, so the splits are not independent replications on them. I also reused them for the later follow-up analyses (velocity, forecasting, prediction objective), so they are clean for the first result and less clean for the later ones. I also did subject-level checks.

**(Backup) How do you know the gain isn't just a training difference?** The two models are trained identically except for the recurrent weights. The velocity experiment adds support: the gain disappears when velocity is supplied and not when meaningless channels are supplied. It is still an interpretation.

**Is the gain too small to matter?** About one degree, roughly a third of a percent of the gait cycle. It is a modest effect and I'd frame it that way; the value is the explanation of when it occurs.

**Why not use a nonlinear readout?** I tested a random forest. The gain shrinks to about 0.005, so the effect is mainly in what a linear readout can read out.

**What did the streaming and novelty work add to the study?** Nothing in the claims. It is tooling, parked.

**What is pre-registration here?** A dated note in the repo, written before the analysis, that fixes the hypothesis and decision rule. Where I changed something afterwards, the note says so.

**What's left from your list?** The literal hidden-state reset test, and held-out speeds and transitions. The context-length and positions-versus-velocities results are done and will be emailed.
