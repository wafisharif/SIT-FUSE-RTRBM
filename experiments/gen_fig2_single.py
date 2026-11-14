"""Regenerates Fig 2 (PCA scatter) for the single-scale (100-episode) TMLR
draft only -- main.tex describes one dataset, not the 100-vs-1000 comparison,
so this produces a single panel rather than gen_fig2_fig3.py's dual-panel
figure. Uses the same production SIT_FUSE checkpoint pipeline for an
apples-to-apples cross-check against the dev-repo numbers already confirmed
in experiments/dev_repo_100/summary.json.
"""
import os
import sys

import numpy as np
import torch
import yaml
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, ConcatDataset

matplotlib.use("Agg")

SIT_FUSE_ROOT = os.environ.get(
    "SIT_FUSE_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "SIT_FUSE"),
)
if not os.path.isdir(os.path.join(SIT_FUSE_ROOT, "src", "sit_fuse")):
    SIT_FUSE_ROOT = "/sessions/gracious-tender-keller/mnt/SIT_FUSE"

sys.path.insert(0, os.path.join(SIT_FUSE_ROOT, "src"))

from sit_fuse.train.pretrain_rtdbn_dc import _load_frozen_encoder  # noqa: E402
from sit_fuse.datasets.rtdbn_data_utils import build_rtdbn_splits  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "paper_figures")
os.makedirs(OUT_DIR, exist_ok=True)

WIN_PREFIX = "C:/Users/wafis/Documents/SIT-FUSE-RTRBM"
LOCAL_PREFIX = os.path.abspath(os.path.join(HERE, ".."))

YAML_PATH = os.path.join(
    SIT_FUSE_ROOT, "src/sit_fuse/config/model/myosuite_reach_rtdbn_plos_biased_100pinned.yaml"
)
ENCODER_OUT_DIR = os.path.join(SIT_FUSE_ROOT, "experiments/sit_fuse_rtdbn_plos_biased_100pinned")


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

encoder_dir = os.path.join(ENCODER_OUT_DIR, "encoder")
train_ds, val_ds, test_ds = build_rtdbn_splits(
    yml_conf, scaler_in_path=os.path.join(encoder_dir, "scaler.pkl")
)
rtdbn = _load_frozen_encoder(yml_conf, encoder_dir)

trainval_ds = ConcatDataset([train_ds, val_ds])
embeddings = get_embeddings(rtdbn, trainval_ds)
print(f"embeddings: {embeddings.shape}")

num_classes = yml_conf["cluster"]["num_classes"]
km = KMeans(n_clusters=num_classes, n_init=20, random_state=42)
assignments = km.fit_predict(embeddings)
unique, counts = np.unique(assignments, return_counts=True)
print(f"clusters used: {len(unique)}/{num_classes}")

pca = PCA(n_components=2)
coords = pca.fit_transform(embeddings)
var_ratio = pca.explained_variance_ratio_
print(f"PCA explained variance: PC1={var_ratio[0]*100:.2f}% PC2={var_ratio[1]*100:.2f}% "
      f"(cumulative {sum(var_ratio)*100:.2f}%)")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
cmap = plt.get_cmap("tab10")
ax.scatter(coords[:, 0], coords[:, 1], c=assignments, cmap=cmap, s=4, alpha=0.45, linewidths=0)
ax.set_xlabel(f"PC1 ({var_ratio[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({var_ratio[1]*100:.1f}%)")
ax.set_title(f"RTDBN embeddings, first two principal components (n={len(embeddings)}, k=10)")
ax.grid(True, alpha=0.2)

legend_elems = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(i), markersize=6, label=f"cluster {i}")
    for i in range(10)
]
fig.legend(handles=legend_elems, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.08))
plt.tight_layout(rect=[0, 0.08, 1, 1])

fpath = os.path.join(OUT_DIR, "fig2_pca.png")
plt.savefig(fpath, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {fpath}")
print(f"n_windows={len(embeddings)}, PC1={var_ratio[0]*100:.2f}%, PC2={var_ratio[1]*100:.2f}%")
