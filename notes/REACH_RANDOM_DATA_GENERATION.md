# myoArmReachRandom-v0 data generation (2026-08-26)

## Truncated file from a killed generation run

`generate_reach_data.py --env_name myoArmReachRandom-v0 --n_episodes 1000
--out_dir data/reach_random_1000 --policy biased` was killed by the
sandbox's per-call time limit after writing 946 full episodes plus one
partial file (`episode_0946.npy`, truncated mid-`np.save`, raised `EOFError`
on load). Regenerated episodes 946-999 with the exact same seeding
(`seed + ep`, same as the original run) to complete the set deterministically
-- verified all 1000 files load cleanly and are (T, 80)-shaped afterward.

## 22.1% of episodes are exactly 3 timesteps -- confirmed as intended env behavior, not a bug

Checked before assuming this was broken: `myoArmReachRandom-v0` inherits
`ReachEnvV0.get_reward_dict()`
(`myosuite/envs/myo/myobase/reach_v0.py`), which sets `done = reach_dist >
far_th` with `far_th=0.35`. Because Random (unlike Fixed) samples a new
target position every reset, ~22% of sampled targets are far enough from
the arm's starting tip position that `reach_dist` already exceeds 0.35m
after the very first action -- so the episode ends immediately by design.
Traced one such episode directly (`info['done']=True` at step 1,
`rwd_dict['penalty']=-1`, target_pos far from tip_pos) to confirm this
before accepting it.

Not something to fix -- it's what "Random" is supposed to do (including
targets that are hard/impossible to reach). Handled the same way the walk
pipeline handles short episodes: `SFTemporalDataset`/`load_and_scale_boundary_safe`-style
per-trial length checks already skip any episode shorter than `seq_len`
before windowing, so these 221 near-instant episodes are automatically and
correctly excluded from training rather than needing new filtering code.

## Final dataset

1000 episodes, 80-dim obs (qpos/qvel/act/tip_pos/target_pos/reach_err --
NOT 78, same myosuite-version-drift note as the Fixed dataset). Length
distribution: 779 episodes run the full 151 steps, 221 terminate at
exactly 3 steps (far_th triggered), matching the mechanism above -- no
other lengths, exactly the two clean modes the mechanism predicts.
