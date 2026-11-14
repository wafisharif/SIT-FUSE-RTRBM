"""Per-cluster kinematic summary statistics, 100-episode dataset."""
import os
import sys

import numpy as np
import torch
import yaml
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, ConcatDataset

SIT_FUSE_ROOT = os.environ.get(
    "SIT_FUSE_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "SIT_FUSE"),
)
if not os.path.isdir(os.path.join(SIT_FUSE_ROOT, "src", "sit_fuse")):
    SIT_FUSE_ROOT = "/sessions/gracious-tender-keller/mnt/SIT_FUSE"
sys.path.insert(0, os.path.join(SIT_FUSE_ROOT, "src"))

from sit_fuse.train.pretrain_rtdbn_dc import _load_frozen_encoder  # noqa: E402
from sit_fuse.datasets.rtdbn_data_utils import build_rtdbn_splits  # noqa: E402

WIN_PREFIX = "C:/Users/wafis/Documents/SIT-FUSE-RTRBM"
LOCAL_PREFIX = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

YAML_PATH = os.path.join(
    SIT_FUSE_ROOT, "src/sit_fuse/config/model/myosuite_reach_rtdbn_plos_biased_100pinned.yaml"
)
OUT_DIR_CFG = os.path.join(SIT_FUSE_ROOT, "experiments/sit_fuse_rtdbn_plos_biased_100pinned")

# Channel layout verified against the live myoArmReachFixed-v0 env
# (obs_keys = ['qpos', 'qvel', 'tip_pos', 'reach_err', 'act']):
QPOS = slice(0, 20)
QVEL = slice(20, 40)
TIP_POS = slice(40, 43)
REACH_ERR = slice(43, 46)
ACT = slice(46, 80)


def read_yaml(fpath):
    with open(fpath, "r") as f:
        return yaml.safe_load(f)


def _encode(rtdbn, x):
    h = x
    for model in rtdbn.models:
        h = model.forward(h)
    return h.mean(dim=1)


def get_embeddings(rtdbn, dataset, batch_size=1024):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_emb = []
    with torch.no_grad():
        for batch in loader:
            x, _ = batch
            all_emb.append(_encode(rtdbn, x))
    return torch.cat(all_emb, dim=0).numpy()


print("Loading N=100 encoder + data...")
yml_conf = read_yaml(YAML_PATH)
data_dir = yml_conf["data"]["data_dir"]
if not os.path.isdir(data_dir):
    rel = data_dir.replace(WIN_PREFIX, "").lstrip("/\\")
    data_dir = os.path.join(LOCAL_PREFIX, rel)
yml_conf["data"]["data_dir"] = data_dir

encoder_dir = os.path.join(OUT_DIR_CFG, "encoder")
train_ds, val_ds, test_ds = build_rtdbn_splits(
    yml_conf, scaler_in_path=os.path.join(encoder_dir, "scaler.pkl")
)
scaler = train_ds.scaler
rtdbn = _load_frozen_encoder(yml_conf, encoder_dir)

trainval_ds = ConcatDataset([train_ds, val_ds])
embeddings = get_embeddings(rtdbn, trainval_ds)
print(f"embeddings: {embeddings.shape}")

num_classes = yml_conf["cluster"]["num_classes"]
km = KMeans(n_clusters=num_classes, n_init=20, random_state=42)
assignments = km.fit_predict(embeddings)
unique, counts = np.unique(assignments, return_counts=True)
print(f"clusters used: {len(unique)}/{num_classes}")

raw_sequences = np.concatenate([train_ds.data_full, val_ds.data_full], axis=0)
assert len(raw_sequences) == len(assignments)

# ── Per-window feature extraction, full population ────────────────────────
n_windows = len(raw_sequences)
reach_err_mean = np.zeros(n_windows)
reach_err_trend = np.zeros(n_windows)
joint_speed_mean = np.zeros(n_windows)
muscle_effort_mean = np.zeros(n_windows)
tip_net_disp = np.zeros(n_windows)
tip_path_len = np.zeros(n_windows)

for i in range(n_windows):
    w = scaler.inverse_transform(raw_sequences[i])  # (20, 80), physical units

    reach_err_mag = np.linalg.norm(w[:, REACH_ERR], axis=-1)
    reach_err_mean[i] = reach_err_mag.mean()
    reach_err_trend[i] = reach_err_mag[-1] - reach_err_mag[0]

    qvel_mag = np.linalg.norm(w[:, QVEL], axis=-1)
    joint_speed_mean[i] = qvel_mag.mean()

    act_mag = np.linalg.norm(w[:, ACT], axis=-1)
    muscle_effort_mean[i] = act_mag.mean()

    tip = w[:, TIP_POS]
    tip_net_disp[i] = np.linalg.norm(tip[-1] - tip[0])
    tip_path_len[i] = np.sum(np.linalg.norm(np.diff(tip, axis=0), axis=-1))

# ── Aggregate per cluster ──────────────────────────────────────────────────
print(f"\n{'cl':>3} {'n':>6} {'reach_err':>10} {'trend':>8} {'joint_spd':>10} "
      f"{'muscle_eff':>11} {'tip_disp':>9} {'tip_path':>9}")
print("-" * 78)

rows = []
for c in range(num_classes):
    idx = assignments == c
    n = idx.sum()
    row = dict(
        cluster=c,
        n=int(n),
        reach_err_mean=reach_err_mean[idx].mean(),
        reach_err_trend=reach_err_trend[idx].mean(),
        joint_speed_mean=joint_speed_mean[idx].mean(),
        muscle_effort_mean=muscle_effort_mean[idx].mean(),
        tip_net_disp=tip_net_disp[idx].mean(),
        tip_path_len=tip_path_len[idx].mean(),
    )
    rows.append(row)
    print(f"{c:>3} {n:>6} {row['reach_err_mean']:>10.4f} {row['reach_err_trend']:>8.4f} "
          f"{row['joint_speed_mean']:>10.4f} {row['muscle_effort_mean']:>11.4f} "
          f"{row['tip_net_disp']:>9.4f} {row['tip_path_len']:>9.4f}")

# ── Global population reference (for judging what's "high"/"low") ─────────
print(f"\n{'ALL':>3} {n_windows:>6} {reach_err_mean.mean():>10.4f} {reach_err_trend.mean():>8.4f} "
      f"{joint_speed_mean.mean():>10.4f} {muscle_effort_mean.mean():>11.4f} "
      f"{tip_net_disp.mean():>9.4f} {tip_path_len.mean():>9.4f}")
print(f"{'std':>3} {'':>6} {reach_err_mean.std():>10.4f} {reach_err_trend.std():>8.4f} "
      f"{joint_speed_mean.std():>10.4f} {muscle_effort_mean.std():>11.4f} "
      f"{tip_net_disp.std():>9.4f} {tip_path_len.std():>9.4f}")

np.save(
    os.path.join(os.path.dirname(__file__), "paper_figures_B", "cluster_kinematics_100.npy"),
    rows,
)
print("\nSaved raw rows to signfix_rerun/paper_figures_B/cluster_kinematics_100.npy")
