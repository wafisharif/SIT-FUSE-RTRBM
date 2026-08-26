"""Diagnostic (not part of the pipeline): tests MuJoCo physics-state save/restore fidelity."""
import numpy as np
import gymnasium as gym
import myosuite  # noqa: F401 -- registers the myosuite envs on import
import mujoco


def find_mj_model_data(env):
    unwrapped = env.unwrapped
    candidates = [
        lambda: (unwrapped.mj_model, unwrapped.mj_data),
        lambda: (unwrapped.sim.model, unwrapped.sim.data),
        lambda: (unwrapped.model, unwrapped.data),
    ]
    for getter in candidates:
        try:
            model, data = getter()
            if model is not None and data is not None:
                return model, data
        except AttributeError:
            continue
    return None, None


def mj_state_save(model, data, spec):
    size = mujoco.mj_stateSize(model, spec)
    state = np.empty(size, dtype=np.float64)
    mujoco.mj_getState(model, data, state, spec)
    return state


def mj_state_restore(model, data, state, spec):
    mujoco.mj_setState(model, data, state, spec)
    mujoco.mj_forward(model, data)


def main(env_name="myoArmReachFixed-v0", seed=42):
    print(f"=== state save/restore diagnostic: {env_name} ===\n")
    spec = mujoco.mjtState.mjSTATE_INTEGRATION  # most complete spec

    env = gym.make(env_name)
    env.action_space.seed(seed)
    env.reset(seed=seed)

    model, data = find_mj_model_data(env)
    if model is None:
        print("Could not resolve model/data, stopping.")
        env.close()
        return
    print("Resolved model/data OK\n")

    for _ in range(5):
        env.step(env.action_space.sample())

    pre_step_state = mj_state_save(model, data, spec)
    real_action = env.action_space.sample()
    trial_action = env.action_space.sample()  # different action, to prove the sim moves

    # Branch A: baseline, one real step from the pre-step point
    obs_a, _, _, _, _ = env.step(real_action)

    # Branch B: restore, throwaway raw-mj_step trial, restore again, same real step as A
    mj_state_restore(model, data, pre_step_state, spec)

    data.ctrl[:] = trial_action
    mujoco.mj_step(model, data)
    trial_err_check = np.linalg.norm(data.qpos)
    print(f"Trial step ran (sanity check, qpos norm after trial: {trial_err_check:.4f})")

    mj_state_restore(model, data, pre_step_state, spec)
    obs_b, _, _, _, _ = env.step(real_action)

    diff = np.abs(obs_a.astype(np.float64) - obs_b.astype(np.float64)).max()
    print(f"\nBranch A (direct step) vs Branch B (trial + restore + step):")
    print(f"  max abs diff = {diff:.8f}  ({'IDENTICAL' if diff == 0 else 'DIFFERS'})")

    env.close()
    print()
    if diff == 0:
        print("RESULT: PASSED. This is exactly the pattern sample_action_biased() uses -- "
              "safe to proceed to the 2-episode smoke test.")
    else:
        print("RESULT: FAILED. Even with call-count parity, restore still doesn't "
              "reproduce the same result. Pasting these numbers back rather than "
              "guessing further -- there's something more fundamental going on.")


if __name__ == "__main__":
    main()
