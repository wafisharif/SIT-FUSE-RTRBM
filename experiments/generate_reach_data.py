import argparse
import os
import numpy as np
import myosuite
import gymnasium as gym


# Biased ("momentum") action policy: nudges a drift vector toward whatever
# action last reduced reach_err (a simple hill-climbing pattern), avoiding
# both uncorrelated-noise observations and MuJoCo state save/restore
# (found unreliable -- see diagnose_state_save_restore.py).

def sample_action_biased(rng, drift, noise_std):
    """One candidate action: drift + Gaussian noise, clipped to [-1, 1]."""
    action_dim = drift.shape[0]
    noise = rng.normal(loc=0.0, scale=noise_std, size=action_dim)
    action = np.clip(drift + noise, -1.0, 1.0)
    return action.astype(np.float32)


def update_drift(drift, action, improved, momentum_lr, decay):
    """Pulls drift toward an improving action, or decays it otherwise."""
    if improved:
        drift = drift + momentum_lr * (action - drift)
    else:
        drift = drift * decay
    return np.clip(drift, -1.0, 1.0)


def generate_episodes(
    env_name="myoArmReachFixed-v0",
    n_episodes=100,
    out_dir="data/reach_fixed",
    seed=42,
    policy="random",
    noise_std=0.3,
    momentum_lr=0.15,
    decay=0.9,
):
    os.makedirs(out_dir, exist_ok=True)

    env = gym.make(env_name)
    env.action_space.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    action_dim = env.action_space.shape[0]

    if policy == "biased":
        print(f"Policy: biased momentum (noise_std={noise_std}, "
              f"momentum_lr={momentum_lr}, decay={decay})")
    else:
        print("Policy: pure random (env.action_space.sample())")

    print(f"Environment: {env_name}")
    print(f"Observation space: {env.observation_space.shape}")
    print(f"Action space: {env.action_space.shape}")
    print(f"Generating {n_episodes} episodes -> {out_dir}/")
    print()

    episode_lengths = []
    episode_final_errs = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        trajectory = [obs]
        done = False

        drift = np.zeros(action_dim, dtype=np.float32)
        prev_err = float(np.linalg.norm(env.unwrapped.obs_dict["reach_err"]))

        while not done:
            if policy == "biased":
                action = sample_action_biased(rng, drift, noise_std)
            else:
                action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            trajectory.append(obs)
            done = terminated or truncated

            new_err = float(np.linalg.norm(env.unwrapped.obs_dict["reach_err"]))
            if policy == "biased":
                improved = new_err < prev_err
                drift = update_drift(drift, action, improved, momentum_lr, decay)
            prev_err = new_err

        trajectory = np.array(trajectory, dtype=np.float32)
        episode_lengths.append(len(trajectory))
        episode_final_errs.append(prev_err)

        fname = os.path.join(out_dir, f"episode_{ep:04d}.npy")
        np.save(fname, trajectory)

        if ep < 5 or ep % 50 == 0 or ep == n_episodes - 1:
            print(f"  Episode {ep:04d}: {len(trajectory)} timesteps, "
                  f"final reach_err norm={prev_err:.4f} -> {fname}")

    env.close()

    print()
    print(f"Done. {n_episodes} episodes saved to {out_dir}/")
    print(f"Episode lengths: min={min(episode_lengths)}, "
          f"max={max(episode_lengths)}, "
          f"mean={np.mean(episode_lengths):.1f}")
    print(f"Final reach_err norm: min={min(episode_final_errs):.4f}, "
          f"max={max(episode_final_errs):.4f}, "
          f"mean={np.mean(episode_final_errs):.4f}")
    print(f"n_visible confirmed: {trajectory.shape[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MyoSuite reaching episodes.")
    parser.add_argument("--env_name", type=str, default="myoArmReachFixed-v0")
    parser.add_argument("--n_episodes", type=int, default=100)
    parser.add_argument("--out_dir", type=str, default="data/reach_fixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy", type=str, default="random", choices=["random", "biased"],
                        help="'random' is pure env.action_space.sample() (default). "
                             "'biased' uses a momentum-biased random walk toward "
                             "reducing reach_err -- see sample_action_biased().")
    parser.add_argument("--noise_std", type=float, default=0.3,
                        help="Std dev of per-step Gaussian noise added to drift (biased policy).")
    parser.add_argument("--momentum_lr", type=float, default=0.15,
                        help="How strongly an improving action pulls drift toward it (biased policy).")
    parser.add_argument("--decay", type=float, default=0.9,
                        help="Multiplicative decay applied to drift after a non-improving step (biased policy).")
    args = parser.parse_args()

    generate_episodes(
        env_name=args.env_name,
        n_episodes=args.n_episodes,
        out_dir=args.out_dir,
        seed=args.seed,
        policy=args.policy,
        noise_std=args.noise_std,
        momentum_lr=args.momentum_lr,
        decay=args.decay,
    )
