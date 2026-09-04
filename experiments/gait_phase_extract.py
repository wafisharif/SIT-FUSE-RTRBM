"""Extracts per-timestep embeddings + phase labels via full-episode forward() rollouts (not mean-pooled windows); see notes/GAIT_PHASE_LABEL_DESIGN.md."""
import glob
import os

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from walk_data_utils import split_walk_files

DATA_DIR = "data/walk_1000"
SEQ_LEN = 30  # only used to rebuild the exact same train/val/test split + scaler as training
N_PHASE_BINS = 4


def build_scaler(scaler_cls=MinMaxScaler):
    """scaler_cls must match whatever the target checkpoint was trained under:
    MinMaxScaler for Bernoulli/fixed-variance Gaussian, StandardScaler for
    RTVarianceGaussianRBM (see notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70)."""
    train_files, _, _, _ = split_walk_files(DATA_DIR, SEQ_LEN)
    scaler = scaler_cls()
    for fpath in train_files:
        scaler.partial_fit(np.load(fpath).astype(np.float32))
    return scaler


def collect_phase_intervals():
    """Returns list of (episode_path, gait_path, [(t_start, t_end), ...])."""
    all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
    all_files = [f for f in all_files if "_gait" not in os.path.basename(f)]
    episodes = []
    for f in all_files:
        gf = os.path.join(DATA_DIR, "gait_labels", os.path.basename(f))
        if not os.path.exists(gf):
            continue
        g = np.load(gf)
        fc = g[:, 0].astype(int)
        if fc.max() < 2:
            continue
        steps = np.where(np.diff(fc, prepend=fc[0]) > 0)[0]
        if len(steps) < 2:
            continue
        intervals = [(int(steps[i]), int(steps[i + 1])) for i in range(len(steps) - 1)
                     if steps[i + 1] > steps[i]]
        if intervals:
            episodes.append((f, gf, intervals))
    return episodes


def extract_embeddings(model, episodes, scaler):
    """Rolls each episode through model.forward(), pulls hidden vectors + phase-bin labels for timesteps inside a valid inter-step interval."""
    all_embeddings = []
    all_phase_bins = []
    all_episode_ids = []

    model.eval()
    with torch.no_grad():
        for ep_idx, (fpath, gpath, intervals) in enumerate(episodes):
            traj = np.load(fpath).astype(np.float32)
            traj_scaled = scaler.transform(traj)
            x = torch.from_numpy(traj_scaled).unsqueeze(0)  # (1, T, n_visible)

            h = model.forward(x)  # (1, T, n_hidden)
            h = h.squeeze(0).numpy()

            for (t_start, t_end) in intervals:
                span = t_end - t_start
                for t in range(t_start, t_end):
                    phase = (t - t_start) / span  # [0, 1)
                    bin_idx = min(int(phase * N_PHASE_BINS), N_PHASE_BINS - 1)
                    all_embeddings.append(h[t])
                    all_phase_bins.append(bin_idx)
                    all_episode_ids.append(ep_idx)

    return (np.array(all_embeddings), np.array(all_phase_bins), np.array(all_episode_ids))


if __name__ == "__main__":
    import logging
    logging.disable(logging.CRITICAL)

    minmax_scaler = build_scaler(MinMaxScaler)
    std_scaler = build_scaler(StandardScaler)
    episodes = collect_phase_intervals()
    print(f"{len(episodes)} episodes with valid inter-step intervals, "
          f"{sum(len(iv) for _, _, iv in episodes)} intervals")

    os.makedirs("experiments/gait_phase", exist_ok=True)

    # Bernoulli RTRBM (trained on MinMax data)
    from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
    m1 = RTRBM(n_visible=152, n_hidden=128, steps=1, learning_rate=0.01,
               momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
    ckpt1 = torch.load("experiments/walk_training/checkpoint.pt", weights_only=False)
    m1.load_state_dict(ckpt1["model_state"])
    emb1, phase1, epid1 = extract_embeddings(m1, episodes, minmax_scaler)
    np.savez("experiments/gait_phase/bernoulli.npz", embeddings=emb1, phase_bins=phase1, episode_ids=epid1)
    print(f"Bernoulli: {emb1.shape[0]} timesteps, embedding dim {emb1.shape[1]}")

    # RTVarianceGaussianRBM (trained on StandardScaler data -- see
    # notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70)
    from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
    m2 = RTVarianceGaussianRBM(n_visible=152, n_hidden=128, steps=1, learning_rate=0.001,
                                momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
    ckpt2 = torch.load("experiments/walk_training_variance/checkpoint.pt", weights_only=False)
    m2.load_state_dict(ckpt2["model_state"])
    emb2, phase2, epid2 = extract_embeddings(m2, episodes, std_scaler)
    np.savez("experiments/gait_phase/variance_gaussian.npz", embeddings=emb2, phase_bins=phase2, episode_ids=epid2)
    print(f"VarianceGaussian: {emb2.shape[0]} timesteps, embedding dim {emb2.shape[1]}")

    print("bin distribution (bernoulli):", np.bincount(phase1))
