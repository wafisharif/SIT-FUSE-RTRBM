# MyoSuite environment pin -- investigation and resolution (2026-08-22)

## Symptom

Generating 1000 episodes for the PLOS follow-up produced 80-dim
observations for `myoArmReachFixed-v0`. The existing TMLR dataset
(`data/reach_fixed`, 100 episodes, generated 2026-07-27) has 78-dim
observations. Encoder training crashed with a tensor shape mismatch
(`n_visible=78` in the config vs. 80 actual features).

## Investigation

1. **Direct data diff.** Loaded `episode_000.npy` (old) and
   `episode_0000.npy` (new). Shapes: `(151, 78)` vs `(151, 80)`. Even the
   78 dimensions the two files share are NOT identical (mean abs diff
   ~0.14) despite both using seed 42 -- ruling out "just 2 extra columns
   appended, everything else the same."

2. **Version-drift hypothesis (checked, then ruled out).** First
   hypothesis was a myosuite package version bump between the two
   generation dates. Checked PyPI's release history directly
   (https://pypi.org/project/MyoSuite/#history): myosuite 2.12.2 was
   uploaded 2026-05-06 and is still the latest release as of 2026-08-22.
   No release happened between 2026-07-27 and today. A plain
   `pip install myosuite` on either date would have resolved to the same
   2.12.2. **This hypothesis is wrong** -- noting explicitly rather than
   quietly dropping it, since it was stated with confidence earlier.

3. **Determinism check.** `experiments/diagnose_obs_drift.py` generates
   "episode 0" twice in the current install, same seed, and diffs them.
   Result: byte-identical, max abs diff 0.0. The current install is fully
   deterministic given a fixed seed -- the discrepancy is not an RNG bug
   in our own seeding code.

4. **Observation component breakdown.** Same script prints each
   `obs_dict` component's size. Current install (myosuite 2.12.2,
   gymnasium 1.2.3):

   ```
   obs_keys in use: ['qpos', 'qvel', 'tip_pos', 'reach_err', 'act']
     qpos      20
     qvel      20
     act       34   (mj_model.na -- muscle/actuator count)
     tip_pos    3
     reach_err  3
   total: 80
   ```

   78 = 80 - 2. Most likely explanation: the underlying musculoskeletal
   arm model (`myo_sim`, a separate asset repo myosuite bundles) had a
   different actuator count (probably 32 instead of 34) in whatever
   environment generated the July 27 data. `mj_model.na` is exactly the
   kind of thing that changes when model assets get revised, independent
   of the top-level myosuite version number on PyPI -- e.g. an editable
   / source install (`pip install -e .`, which myosuite's own README
   offers as an option) pinned to a different `myo_sim` submodule commit
   than what's vendored in the 2.12.2 wheel.

5. **Where the July 27 data actually came from: unrecoverable.** No
   version pin existed anywhere in this repo (`pyproject.toml` didn't
   even list myosuite/gymnasium as dependencies before this fix). No
   lock file, no git history for the gitignored `.npy` data, no record of
   which environment (this machine, a different one, an editable
   install) produced it. Asked directly -- not known. Further forensic
   effort here has no more leads to chase.

## Resolution

Rather than documenting this as an unresolved limitation, the fix is to
close the reproducibility gap going forward instead of chasing the one
that already happened:

- **Pinned** `myosuite==2.12.2` and `gymnasium==1.2.3` in
  `pyproject.toml`. This exact environment is now the canonical one for
  all future data generation.
- **Verified deterministic** (step 3 above) -- this environment can be
  trusted to reproduce byte-identical data given a fixed seed, which the
  July 27 environment was never verified to be.
- **Created a clean, apples-to-apples 100-episode baseline**
  (`data/reach_fixed_100_pinned`, config
  `myosuite_reach_rtdbn_100pinned.yaml`) -- episodes 0000-0099 of the
  1000-episode PLOS set, i.e. the exact same pinned environment as PLOS,
  just truncated to 100 episodes. Any 100-vs-1000 comparison going
  forward should use this, not the original `data/reach_fixed`.

## Dataset status going forward

| Dataset | Path | Dims | Environment | Use for |
|---|---|---|---|---|
| TMLR original | `data/reach_fixed` | 78 | Unknown, unrecoverable, generated 2026-07-27 | Historical reference only. Do NOT use for new comparisons -- environment can't be verified or reproduced. TMLR's actual reported paper numbers come from the separate dev-repo path and are unaffected by any of this. |
| PLOS 1000-episode | `data/reach_fixed_1000` | 80 | Pinned: myosuite==2.12.2, gymnasium==1.2.3 | PLOS follow-up training. |
| Clean 100-episode baseline | `data/reach_fixed_100_pinned` | 80 | Same pinned env as above (first 100 episodes) | Apples-to-apples N=100 vs N=1000 comparison for the PLOS paper's data-scaling analysis. |

Both new datasets also benefit from the trial-boundary windowing fix in
`rtdbn_data_utils.py` (see main session notes) -- the original
`data/reach_fixed` run never had that fix applied.
