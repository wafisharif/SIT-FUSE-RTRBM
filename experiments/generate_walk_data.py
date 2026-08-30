import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "myoleg_reflex"))
from ReflexCtrInterface import MyoLegReflex


# DEP-RL (MyoSuite's other locomotion baseline) produces RL-optimized gait
# that the literature documents as unnatural (excess co-contraction, joint
# bending) -- not what a biomechanics-focused submission wants. This uses
# the Song & Geyer reflex controller instead: published, human-validated
# against real kinematics/GRF/EMG. The bundled implementation needed real
# fixes to run at all against current myosuite/mujoco -- see the header of
# myoleg_reflex/ReflexCtrInterface.py for exactly what was wrong and why.
#
# Episodes are short (the walker falls after a handful of steps -- verified
# this is the controller's actual behavior against the current myo_sim leg
# model, not a bug in the fixes: dynamics are smooth/non-glitchy, and the
# pattern holds across seeds). Each episode still spans at least one full
# gait cycle (2+ footsteps) in most cases, which is what the data note's
# windowing needs -- episodes aren't required to sustain indefinite walking.
# footstep count is saved per episode so downstream code can filter for
# "at least one full cycle" rather than silently including degenerate
# (fell-without-stepping) episodes.

def generate_episodes(
    n_episodes=100,
    out_dir="data/walk",
    seed=42,
    dt=0.01,
    mode="3D",
    sim_time=10.0,
    max_steps=3000,
    start_ep=0,
):
    os.makedirs(out_dir, exist_ok=True)
    gait_dir = os.path.join(out_dir, "gait_labels")
    os.makedirs(gait_dir, exist_ok=True)
    params = np.loadtxt(
        os.path.join(os.path.dirname(__file__), "myoleg_reflex", "baseline_params.txt")
    )

    print(f"Generating episodes {start_ep}..{n_episodes - 1} -> {out_dir}/")
    print()

    episode_lengths = []
    episode_footsteps = []

    for ep in range(start_ep, n_episodes):
        ep_seed = seed + ep
        myo = MyoLegReflex(dt=dt, mode=mode, sim_time=sim_time, seed=ep_seed)
        myo.set_control_params(params)
        myo.reset()

        trajectory = []
        footstep_counts = []
        r_contacts = []
        l_contacts = []

        steps = 0
        done = False
        while not done and steps < max_steps:
            out_dict, done, t, act = myo.run_reflex_step()

            obs = np.concatenate([
                myo.env.mj_data.qpos,
                myo.env.mj_data.qvel,
                myo.env.mj_data.act,
                myo.env.mj_data.get_body_xpos("pelvis"),
            ]).astype(np.float32)
            trajectory.append(obs)

            footstep_counts.append(myo.footstep["n"])
            r_contacts.append(myo.footstep["r_contact"])
            l_contacts.append(myo.footstep["l_contact"])

            steps += 1

        trajectory = np.array(trajectory, dtype=np.float32)
        n_footsteps = myo.footstep["n"]
        episode_lengths.append(len(trajectory))
        episode_footsteps.append(n_footsteps)

        np.save(os.path.join(out_dir, f"episode_{ep:04d}.npy"), trajectory)
        # Auxiliary gait-phase ground truth -- never fed into training,
        # matching the data note's labeling policy. footstep_count lets
        # downstream code derive phase (time since last heel-strike);
        # r/l_contact are the raw stance/swing signal underneath it.
        np.save(
            os.path.join(gait_dir, f"episode_{ep:04d}.npy"),
            np.stack([footstep_counts, r_contacts, l_contacts], axis=1).astype(np.float32),
        )

        if ep < 5 or ep % 50 == 0 or ep == n_episodes - 1:
            print(f"  Episode {ep:04d}: {len(trajectory)} timesteps, "
                  f"{n_footsteps} footsteps -> {out_dir}/episode_{ep:04d}.npy")

    episode_lengths = np.array(episode_lengths)
    episode_footsteps = np.array(episode_footsteps)
    usable = episode_footsteps >= 2  # at least one full gait cycle

    n_processed = len(episode_lengths)
    print()
    print(f"Done. {n_processed} episodes saved to {out_dir}/ "
          f"(range {start_ep}..{n_episodes - 1})")
    print(f"Episode lengths: min={episode_lengths.min()}, max={episode_lengths.max()}, "
          f"mean={episode_lengths.mean():.1f}")
    print(f"Footsteps per episode: min={episode_footsteps.min()}, "
          f"max={episode_footsteps.max()}, mean={episode_footsteps.mean():.2f}")
    print(f"Episodes with >=1 full gait cycle (>=2 footsteps): "
          f"{usable.sum()}/{n_processed} ({100*usable.mean():.1f}%)")
    print(f"n_visible confirmed: {trajectory.shape[1]}")
    if usable.mean() < 0.5:
        print()
        print("WARNING: fewer than half of episodes reached a full gait cycle.")
        print("Check gait_labels/episode_*.npy before trusting this dataset for training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MyoSuite walking episodes via the Song-Geyer reflex controller.")
    parser.add_argument("--n_episodes", type=int, default=100)
    parser.add_argument("--out_dir", type=str, default="data/walk")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--mode", type=str, default="3D", choices=["2D", "3D"])
    parser.add_argument("--sim_time", type=float, default=10.0)
    parser.add_argument("--max_steps", type=int, default=3000,
                        help="Safety cap per episode in case termination never fires.")
    parser.add_argument("--start_ep", type=int, default=0,
                        help="Resume from this episode index (deterministic per-seed, safe to re-run/chunk).")
    args = parser.parse_args()

    generate_episodes(
        n_episodes=args.n_episodes,
        out_dir=args.out_dir,
        seed=args.seed,
        dt=args.dt,
        mode=args.mode,
        sim_time=args.sim_time,
        max_steps=args.max_steps,
        start_ep=args.start_ep,
    )
