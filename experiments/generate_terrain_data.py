import argparse
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "myoleg_reflex"))
from ReflexCtrInterface import MyoLegReflex

ENVS = {
    "flat": "myoLegStandRandom-v0",
    "rough": "myoLegRoughTerrainWalk-v0",
    "hilly": "myoLegHillyTerrainWalk-v0",
    "stair": "myoLegStairTerrainWalk-v0",
}


def generate(terrain, n_episodes, out_dir, seed, dt=0.01, sim_time=10.0, max_steps=3000):
    d = os.path.join(out_dir, terrain)
    os.makedirs(d, exist_ok=True)
    params = np.loadtxt(os.path.join(HERE, "myoleg_reflex", "baseline_params.txt"))
    lens, foots = [], []
    for ep in range(n_episodes):
        myo = MyoLegReflex(dt=dt, mode="3D", sim_time=sim_time, seed=seed + ep, env_id=ENVS[terrain])
        myo.set_control_params(params)
        myo.reset()
        traj, gait = [], []
        done, n = False, 0
        while not done and n < max_steps:
            _, done, _, _ = myo.run_reflex_step()
            data = myo.env.mj_data
            traj.append(np.concatenate([data.qpos, data.qvel, data.act,
                                        data.get_body_xpos("pelvis")]).astype(np.float32))
            gait.append([myo.footstep["n"], myo.footstep["r_contact"], myo.footstep["l_contact"]])
            n += 1
        np.save(os.path.join(d, f"episode_{ep:04d}.npy"), np.array(traj, dtype=np.float32))
        np.save(os.path.join(d, f"episode_{ep:04d}_gait.npy"), np.array(gait, dtype=np.float32))
        lens.append(n)
        foots.append(myo.footstep["n"])
    lens, foots = np.array(lens), np.array(foots)
    print(f"RESULT {terrain}: n={n_episodes} len min/med/mean/max={lens.min()}/{np.median(lens)}/"
          f"{lens.mean():.1f}/{lens.max()} footsteps mean={foots.mean():.2f} "
          f"frac>=2={np.mean(foots >= 2):.2f} unique_lengths={len(set(lens.tolist()))}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--terrain", nargs="+", default=list(ENVS))
    p.add_argument("--n_episodes", type=int, default=30)
    p.add_argument("--out_dir", default=os.path.join(HERE, "..", "data", "terrain"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    for t in a.terrain:
        generate(t, a.n_episodes, a.out_dir, a.seed)
