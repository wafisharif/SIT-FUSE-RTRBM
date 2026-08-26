"""Regenerates Fig 2 (PCA scatter) and Fig 3 (cluster examples) using the production SIT_FUSE checkpoints."""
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

# Absolute path, anchored to this script's location.
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Windows path prefix -> local mount prefix.
WIN_PREFIX = "C:/Users/wafis/Documents/SIT-FUSE-RTRBM"
LOCAL_PREFIX = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

CONFIGS = {
    "100": {
        "yaml": os.path.join(SIT_FUSE_ROOT, "src/sit_fuse/config/model/myosuite_reach_rtdbn_plos_biased_100pinned.yaml"),
        "out_dir": os.path.join(SIT_FUSE_ROOT, "experiments/sit_fuse_rtdbn_plos_biased_100pinned"),
        "label": "100 episodes",
    },
    "1000": {
        "yaml": os.path.join(SIT_FUSE_ROOT, "src/sit_fuse/config/model/myosuite_reach_rtdbn_plos_biased.yaml"),
        "out_dir": os.path.join(SIT_FUSE_ROOT, "experiments/sit_fuse_rtdbn_plos_biased"),
        "label": "1000 episodes",
    },
}

# Observation channel layout, VERIFIED against the live myoArmReachFixed-v0
# env (myosuite.envs.myo.myobase.reach_v0.ReachEnvV0), not assumed:
#   obs_keys = ['qpos', 'qvel', 'tip_pos', 'reach_err', 'act']
#   qpos(20) + qvel(20) + tip_pos(3) + reach_err(3) + act(34) = 80
# This order does NOT match what an earlier draft of the paper stated
# (it had 'act' before tip_pos/reach_err) -- fixed in rtrbm_paper.tex
# alongside this script.
REACH_ERR_SLICE = slice(43, 46)


def read_yaml(fpath):
    with open(fpath, "r") as f:
        return yaml.safe_load(f)


def _encode(rtdbn, x):
    """Mirrors RTDBN_DC._encode: mean-pools the last layer's hidden-state sequence over time."""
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


def run_one_config(key, cfg):
    print(f"\n{'=' * 60}\n{cfg['label']}\n{'=' * 60}")
    yml_conf = read_yaml(cfg["yaml"])

    data_dir = yml_conf["data"]["data_dir"]
    if not os.path.isdir(data_dir):
        rel = data_dir.replace(WIN_PREFIX, "").lstrip("/\\")
        data_dir = os.path.join(LOCAL_PREFIX, rel)
    yml_conf["data"]["data_dir"] = data_dir
    print(f"  data_dir: {data_dir}")

    encoder_dir = os.path.join(cfg["out_dir"], "encoder")
    train_ds, val_ds, test_ds = build_rtdbn_splits(
        yml_conf, scaler_in_path=os.path.join(encoder_dir, "scaler.pkl")
    )
    scaler = train_ds.scaler
    print(f"  train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")

    rtdbn = _load_frozen_encoder(yml_conf, encoder_dir)

    trainval_ds = ConcatDataset([train_ds, val_ds])
    embeddings = get_embeddings(rtdbn, trainval_ds)
    print(f"  embeddings: {embeddings.shape}")

    num_classes = yml_conf["cluster"]["num_classes"]
    fit_cap = 20000
    km = KMeans(n_clusters=num_classes, n_init=20, random_state=42)
    if len(embeddings) > fit_cap:
        rng = np.random.default_rng(42)
        fit_idx = rng.choice(len(embeddings), size=fit_cap, replace=False)
        km.fit(embeddings[fit_idx])
        assignments = km.predict(embeddings)
    else:
        assignments = km.fit_predict(embeddings)

    unique, counts = np.unique(assignments, return_counts=True)
    print(f"  clusters used: {len(unique)}/{num_classes}")

    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)
    var_ratio = pca.explained_variance_ratio_
    print(f"  PCA explained variance: PC1={var_ratio[0]*100:.1f}% "
          f"PC2={var_ratio[1]*100:.1f}% (cumulative {sum(var_ratio)*100:.1f}%)")

    # Raw (unscaled) sequences, in the same order as embeddings/assignments
    # -- both datasets built with do_shuffle set once at construction, then
    # iterated here with shuffle=False, so data_full order == embeddings
    # order exactly.
    raw_sequences = np.concatenate(
        [train_ds.data_full, val_ds.data_full], axis=0
    )

    return {
        "label": cfg["label"],
        "embeddings": embeddings,
        "assignments": assignments,
        "coords": coords,
        "var_ratio": var_ratio,
        "raw_sequences": raw_sequences,
        "scaler": scaler,
        "num_classes": num_classes,
    }


results = {key: run_one_config(key, cfg) for key, cfg in CONFIGS.items()}

# ── Fig 2: PCA scatter, side by side ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
cmap = plt.get_cmap("tab10")

for ax, key in zip(axes, ["100", "1000"]):
    r = results[key]
    sc = ax.scatter(
        r["coords"][:, 0], r["coords"][:, 1],
        c=r["assignments"], cmap=cmap, s=3, alpha=0.4, linewidths=0,
    )
    ax.set_xlabel(f"PC1 ({r['var_ratio'][0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({r['var_ratio'][1]*100:.1f}%)")
    ax.set_title(f"{r['label']} (k-means, k=10)")
    ax.grid(True, alpha=0.2)

legend_elems = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(i),
           markersize=6, label=f"cluster {i}")
    for i in range(10)
]
fig.legend(handles=legend_elems, loc="lower center", ncol=10, fontsize=7,
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle("RTDBN embeddings, first two principal components", fontsize=12)
plt.tight_layout(rect=[0, 0.03, 1, 1])
fpath = os.path.join(OUT_DIR, "fig2_pca.png")
plt.savefig(fpath, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {fpath}")

# ── Fig 3: cluster examples, 100-episode scale (more legible at this
# density than the 1000-episode scale; noted in the caption) ─────────────
r = results["100"]
n_classes = r["num_classes"]
fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharex=True, sharey=True)
axes = axes.ravel()
rng = np.random.default_rng(42)

for c in range(n_classes):
    ax = axes[c]
    idx = np.where(r["assignments"] == c)[0]
    if len(idx) == 0:
        ax.set_title(f"cluster {c} (empty)")
        continue
    sample_idx = rng.choice(idx, size=min(15, len(idx)), replace=False)

    all_curves = []
    for i in sample_idx:
        window = r["raw_sequences"][i]  # (seq_len, 80), MinMax-scaled
        window_unscaled = r["scaler"].inverse_transform(window)
        reach_err = window_unscaled[:, REACH_ERR_SLICE]
        reach_err_mag = np.linalg.norm(reach_err, axis=-1)
        all_curves.append(reach_err_mag)
        ax.plot(reach_err_mag, color=cmap(c), alpha=0.35, linewidth=1)

    mean_curve = np.mean(all_curves, axis=0)
    ax.plot(mean_curve, color=cmap(c), alpha=1.0, linewidth=2.5)
    ax.set_title(f"cluster {c}  (n={len(idx)})", fontsize=10)
    ax.grid(True, alpha=0.2)

for ax in axes[5:]:
    ax.set_xlabel("timestep in 20-step window")
for ax in [axes[0], axes[5]]:
    ax.set_ylabel("reach error norm (m)")

fig.suptitle(
    "Reach-error magnitude by k-means cluster, 100-episode dataset\n"
    "(15 example windows per cluster, thin lines; mean, bold line)",
    fontsize=12,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
fpath = os.path.join(OUT_DIR, "fig3_cluster_examples.png")
plt.savefig(fpath, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {fpath}")

print("\nDone.")
