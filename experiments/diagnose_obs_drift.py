"""Diagnostic (not part of the pipeline): checks determinism and obs_dict composition for myoArmReachFixed-v0."""
import numpy as np
import gymnasium as gym
import myosuite  # noqa: F401 -- registers the myosuite envs on import


def obs_component_report(env_name="myoArmReachFixed-v0", seed=42):
    env = gym.make(env_name)
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)

    print(f"=== obs component report: {env_name} ===")
    print(f"Total obs vector length: {obs.shape}")

    unwrapped = env.unwrapped
    print(f"obs_keys in use: {getattr(unwrapped, 'obs_keys', 'NOT FOUND')}")

    obs_dict = getattr(unwrapped, "obs_dict", None)
    if obs_dict is not None:
        total = 0
        for k, v in obs_dict.items():
            v = np.asarray(v)
            size = v.size
            total += size
            print(f"  {k:15s} shape={v.shape} size={size}")
        print(f"  (sum of ALL obs_dict entries: {total} -- obs vector only "
              f"includes the ones listed in obs_keys above)")
    else:
        print("  Could not find obs_dict on env.unwrapped -- inspect "
              "env.unwrapped attributes manually.")

    mj_model = getattr(unwrapped, "mj_model", None) or getattr(unwrapped, "sim", None)
    if mj_model is not None:
        try:
            print(f"  mj_model.nq (qpos dim): {mj_model.nq}")
            print(f"  mj_model.nv (qvel dim): {mj_model.nv}")
            print(f"  mj_model.na (actuator/muscle count): {mj_model.na}")
        except AttributeError:
            pass

    env.close()
    print()


def determinism_check(env_name="myoArmReachFixed-v0", seed=42):
    def gen_one():
        env = gym.make(env_name)
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        traj = [obs]
        done = False
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            traj.append(obs)
            done = terminated or truncated
        env.close()
        return np.array(traj, dtype=np.float32)

    print(f"=== determinism check: {env_name}, seed={seed} ===")
    ep_a = gen_one()
    ep_b = gen_one()

    print(f"shape A: {ep_a.shape}, shape B: {ep_b.shape}")
    if ep_a.shape != ep_b.shape:
        print("DIFFERENT SHAPES -- episode length itself is nondeterministic.")
        return

    identical = np.array_equal(ep_a, ep_b)
    max_diff = np.abs(ep_a - ep_b).max()
    print(f"byte-identical: {identical}")
    print(f"max abs diff: {max_diff}")
    if identical:
        print("Seeding is fully deterministic within this install. Any "
              "difference from the old 100-episode dataset is real "
              "environment/model drift, not an RNG bug.")
    else:
        print("NOT deterministic even within the SAME install/session. "
              "There's an RNG source env.reset(seed=...) isn't controlling "
              "-- needs to be found before this dataset can be called "
              "reproducible at all.")
    print()


if __name__ == "__main__":
    obs_component_report()
    determinism_check()
