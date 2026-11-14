"""Per-channel, feature-normalized reconstruction quality for the canonical
RTVarianceGaussianRBM encoder (T=20, n_h=64), addressing Nick's request that
a global MSE can be dominated by high-variance channels. Loads the already-
trained encoder checkpoint (experiments/signfix_rerun/dev_repo_100_B/encoder_final_state.pt)
-- no retraining -- and reports per-channel R^2 (1 - MSE/Var) on the held-out
test split, plus a channel-group breakdown (qpos/qvel/tip_pos/reach_err/act).
"""
import glob
import os
import sys

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
os.chdir(REPO)

from sit_fuse_rtrbm.temporal.rtdbn import RTDBN
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset

DATA_DIR = os.path.join(REPO, "data", "reach_fixed_biased_100")
SEQ_LEN = 20
N_VISIBLE = 80
N_HIDDEN = 64
SEED = 42

QPOS = slice(0, 20)
QVEL = slice(20, 40)
TIP_POS = slice(40, 43)
REACH_ERR = slice(43, 46)
ACT = slice(46, 80)
GROUPS = {"qpos": QPOS, "qvel": QVEL, "tip_pos": TIP_POS, "reach_err": REACH_ERR, "act": ACT}

all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
np.random.seed(SEED)
indices = np.random.permutation(len(all_files))
n_train = int(len(all_files) * 0.70)
n_val = int(len(all_files) * 0.85)
train_files = [all_files[i] for i in indices[:n_train]]
test_files = [all_files[i] for i in indices[n_val:]]
print(f"test episodes: {len(test_files)}")

scaler = StandardScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))


def _window_single_trial(data, seq_len):
    n_timesteps, n_features = data.shape
    n_sequences = n_timesteps - seq_len + 1
    sequences = np.zeros((n_sequences, seq_len, n_features), dtype=np.float32)
    for i in range(n_sequences):
        sequences[i] = data[i:i + seq_len]
    return sequences


def build_dataset(files):
    all_seq = []
    for fpath in files:
        ep = scaler.transform(np.load(fpath).astype(np.float32))
        all_seq.append(_window_single_trial(ep, SEQ_LEN))
    seqs = np.concatenate(all_seq, axis=0)
    ds = SFTemporalDataset()
    ds.data_full = seqs
    ds.targets_full = np.zeros(len(seqs))
    ds.seq_len = SEQ_LEN
    ds.transform = None
    return ds


test_ds = build_dataset(test_files)
print(f"test windows: {len(test_ds)}")

torch.manual_seed(SEED)
model = RTDBN(
    model=("variance_gaussian",), n_visible=N_VISIBLE, n_hidden=(N_HIDDEN,),
    steps=(1,), learning_rate=(0.001,), momentum=(0.0,), decay=(0.0,),
    temperature=(1.0,), use_gpu=False, n_clusters=10,
)
model.models[0].load_state_dict(
    torch.load(os.path.join(REPO, "experiments", "signfix_rerun", "dev_repo_100_B", "encoder_final_state.pt"),
               map_location="cpu", weights_only=False)
)
print("Loaded canonical T=20, n_h=64 encoder checkpoint (no retraining).")

mse_scalar, recon = model.models[0].reconstruct(test_ds)
print(f"Aggregate (summed-over-time, as reported in the paper) test MSE: {float(mse_scalar):.2f}")

# recon: (n_windows, seq_len, n_visible) in SCALED (StandardScaler) units,
# matching test_ds.data_full's scale -- both are on the same StandardScaler
# convention, so per-channel error here is directly interpretable as
# "fraction of that channel's own (unit) variance left unexplained."
data = torch.as_tensor(test_ds.data_full)
recon = recon.detach().cpu()
err = (data - recon) ** 2  # (N, T, 80)

# Per-channel, per-timestep-averaged normalized MSE (R^2-style: channel data
# is StandardScaler'd, so its true variance is 1.0 by construction on TRAIN;
# on test data actual variance may differ slightly, so we report both the
# raw per-channel MSE and R^2 against the *test* channel's own variance).
per_channel_mse = err.mean(dim=(0, 1)).numpy()  # (80,)
test_flat = data.reshape(-1, N_VISIBLE).numpy()
per_channel_var = test_flat.var(axis=0)
per_channel_r2 = 1.0 - per_channel_mse / np.maximum(per_channel_var, 1e-8)

print(f"\nPer-element (per-timestep, per-channel) MSE, averaged: {per_channel_mse.mean():.4f}")
print(f"Median per-channel R^2 (1 - MSE/Var): {np.median(per_channel_r2):.4f}")
print(f"Channels with R^2 < 0 (worse than predicting the mean): "
      f"{int((per_channel_r2 < 0).sum())}/{N_VISIBLE}")

print(f"\n{'group':>10} {'n_ch':>5} {'mean MSE':>10} {'median R2':>10} {'min R2':>8} {'R2<0':>6}")
print("-" * 55)
for name, sl in GROUPS.items():
    g_mse = per_channel_mse[sl]
    g_r2 = per_channel_r2[sl]
    print(f"{name:>10} {sl.stop-sl.start:>5} {g_mse.mean():>10.4f} {np.median(g_r2):>10.4f} "
          f"{g_r2.min():>8.4f} {int((g_r2<0).sum()):>6}")

import json
result = {
    "aggregate_summed_mse": float(mse_scalar),
    "per_element_mse_mean": float(per_channel_mse.mean()),
    "median_channel_r2": float(np.median(per_channel_r2)),
    "n_channels_r2_negative": int((per_channel_r2 < 0).sum()),
    "n_channels_total": N_VISIBLE,
    "by_group": {
        name: {
            "mean_mse": float(per_channel_mse[sl].mean()),
            "median_r2": float(np.median(per_channel_r2[sl])),
            "min_r2": float(per_channel_r2[sl].min()),
            "n_r2_negative": int((per_channel_r2[sl] < 0).sum()),
        } for name, sl in GROUPS.items()
    },
}
out_path = os.path.join(REPO, "experiments", "signfix_rerun", "paper_figures_B", "normalized_mse_result.json")
with open(out_path, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved: {out_path}")
