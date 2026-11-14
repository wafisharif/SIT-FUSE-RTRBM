# Terrain environments: feasibility check (Oct 25)

Code added: `experiments/generate_terrain_data.py`, `experiments/probe_terrain_walk.py`. `MyoLegReflex` gained an optional `env_id` argument (default unchanged, so earlier walk data is unaffected). Data: `data/terrain/{flat,rough,hilly,stair}/` (30 episodes each).

All three terrain envs (`myoLeg{Rough,Hilly,Stair}TerrainWalk-v0`) share the flat model dimensions (nq 35, nv 34, nu 80), so the Song-Geyer reflex controller runs on them unmodified.

| Terrain | Episode length (steps, dt=0.01) | Footsteps (mean) | Episodes with >=2 footsteps | Unique lengths of 30 |
|---|---|---|---|---|
| flat | 22 / 46.5 / 57.0 / 143 (min/med/mean/max) | 1.77 | 0.50 | 26 |
| rough | 25 / 47 / 44.3 / 60 | 1.17 | 0.23 | 20 |
| hilly | 33 / 33 / 33 / 33 | 0.00 | 0.00 | 1 |
| stair | 55 / 55 / 55 / 55 | 1.00 | 0.00 | 1 |

Problems for a terrain-separation experiment:
1. Episodes are 0.2 to 0.6 s long, shorter than one gait cycle. The controller falls on every terrain (also true of the flat TMLR walk data, median 50 steps).
2. Hilly and stair episodes are identical across seeds (across-episode std of frames about 1e-7). Their terrain geometry is fixed and the controller is deterministic, so these are 30 copies of one trajectory.
3. Terrain is confounded with episode length and fall time (hilly 33, stair 55), so any "terrain separation" could just be fall timing.

Conclusion: this data cannot support the claim that embeddings separate terrain-induced gait changes. Do not run the encoder experiment on it as designed.
