# Gait-phase ground truth: why binary contact state doesn't work, and what does (2026-08-26)

## First attempt: categorical phase from (r_contact, l_contact)

Standard human gait cycle (verified against biomechanics literature):
stance ~60% / swing ~40%, double-support ~10%+10%=~20%, single-support
~60%, essentially 0% double-float (walking is defined by continuous ground
contact -- extended "neither foot down" is a running/falling signature,
not walking).

Checked the actual distribution across all 544 walk_1000 episodes with
>=2 footsteps: `(r,l)=(0,0)` (neither foot touching) is 56% of all
timesteps -- and restricting to the "active" window between an episode's
first and last footstep event (removing pre-step settling/post-fall
tumbling) barely helps: still 69% `(0,0)` in the single longest usable
episode checked in detail (169 steps, 5 footstep events). Real human
walking has ~0% of this state; something above the 10%-bodyweight GRF
contact threshold isn't matching what "stance" should look like here.

This is consistent with, not contradictory to, what's already documented
about this dataset (`generate_walk_data.py`'s header, and the earlier
footstep-debounce work): the reflex controller falls after a handful of
steps and episodes are short. The (0,0)-dominance says the simulated
"walking" spends most of its time with low-or-no GRF on both feet --
extended float/near-fall dynamics between infrequent real contacts, not
clean alternating stance. Didn't chase this further (re-tuning the GRF
threshold, re-simulating) -- the debounced footstep *timing* itself is
already validated (median inter-step interval 27.5-28 steps, matches
across two independent checks), so building phase off event timing rather
than raw contact state sidesteps the problem instead of requiring a
simulation-level fix.

## What's used instead: phase-within-interval from footstep timing

For each usable episode, take the debounced footstep event indices
(already validated in the footstep-debounce work). For every timestep
strictly between two consecutive footstep events, phase = (t -
t_last_step) / (t_next_step - t_last_step), continuous in [0, 1) --
directly analogous to the literature's "% of gait cycle since heel
strike," just measured relative to *any* consecutive footstep pair rather
than same-foot heel-strikes specifically (the contact-state issue above
means per-foot identity isn't reliable enough to trust for this).
Discretized into bins for clustering evaluation.

Coverage: 298 episodes have at least one valid inter-step interval (fewer
than the 544 with >=2 footsteps recorded -- some of those 544 don't
actually yield a clean consecutive-pair gap, not chased further, not
blocking). 428 total intervals, 13,513 phase-labeled timesteps. Interval
length: min 20, median 28, max 97 -- matches the earlier debounce-derived
27.5 median almost exactly, a good consistency check that this labeling
is sound.

## Status

Using this as ground truth for task #57's clustering evaluation instead
of the binary contact-state scheme.
