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

params = np.loadtxt(os.path.join(HERE, "myoleg_reflex", "baseline_params.txt"))
n_ep = int(sys.argv[1]) if len(sys.argv) > 1 else 5
names = sys.argv[2:] or list(ENVS)

for name in names:
    lens, steps_, hf = [], [], []
    for ep in range(n_ep):
        myo = MyoLegReflex(dt=0.01, mode="3D", sim_time=10.0, seed=42 + ep, env_id=ENVS[name])
        myo.set_control_params(params)
        myo.reset()
        m = myo.env.mj_model._model
        hf.append(float(np.abs(np.asarray(m.hfield_data)).sum()))
        n, done = 0, False
        while not done and n < 3000:
            _, done, _, _ = myo.run_reflex_step()
            n += 1
        lens.append(n)
        steps_.append(myo.footstep["n"])
    print(f"RESULT {name}: lengths={lens} footsteps={steps_} hfield_sum={[round(x,2) for x in hf]}", flush=True)
