"""Supplementary material for Nick's 'cherry-picking' concern on Figure 3:
shows reach-error-norm traces for ALL 10 clusters (not just the 3 largest),
plus a full per-cluster kinematic summary table, using the same dev-repo
primary pipeline/clustering as fig2_pca.png and fig3_cluster_examples.png.
No retraining -- reuses cached trainval_embeddings.npy and rebuilds raw
windows deterministically, same as gen_fig3_devrepo.py.
"""
import glob
import json
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_DIR = os.path.join(REPO, "data", "reach_fixed_biased_100")
OUT_DIR = os.path.join(HERE, "paper_figures_B")
os.makedirs(OUT_DIR, exist_ok=True)

SEQ_LEN = 20
SEED = 42
N_CLUSTERS = 10
N_EXAMPLES = 10

QPOS = slice(0, 20)
QVEL = slice(20, 40)
TIP_POS = slice(40, 43)
REACH_ERR = slice(43, 46)
ACT = slice(46, 80)

all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
np.random.seed(SEED)
indices = np.random.permutation(len(all_files))
n_train = int(len(all_files) * 0.70)
n_val = int(len(all_files) * 0.85)
train_files = [all_files[i] for i in indices[:n_train]]
val_files = [all_files[i] for i in indices[n_train:n_val]]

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


def build_raw_windows(files):
    all_sequences = []
    for fpath in files:
        ep = scaler.transform(np.load(fpath).astype(np.float32))
        all_sequences.append(_window_single_trial(ep, SEQ_LEN))
    return np.concatenate(all_sequences, axis=0)


raw_windows = build_raw_windows(train_files + val_files)
embeddings = np.load(os.path.join(HERE, "dev_repo_100_B", "trainval_embeddings.npy"))
assert len(embeddings) == len(raw_windows)

km = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
assignments = km.fit_predict(embeddings)
unique, counts = np.unique(assignments, return_counts=True)
print(f"all 10 clusters: {dict(zip(unique.tolist(), counts.tolist()))}")

fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharex=True, sharey=True)
axes = axes.ravel()
rng = np.random.default_rng(SEED)
cmap = plt.get_cmap("tab10")

summary_all = {}
for c in range(N_CLUSTERS):
    ax = axes[c]
    idx = np.where(assignments == c)[0]
    n = len(idx)
    sample_idx = rng.choice(idx, size=min(N_EXAMPLES, n), replace=False)
    color = cmap(c)

    re_all, js_all, me_all, td_all, trend_all = [], [], [], [], []
    curves = []
    for i in sample_idx:
        w = scaler.inverse_transform(raw_windows[i])
        re = np.linalg.norm(w[:, REACH_ERR], axis=-1)
        curves.append(re)
        ax.plot(re, color=color, alpha=0.3, linewidth=1)
    mean_curve = np.mean(curves, axis=0)
    ax.plot(mean_curve, color=color, alpha=1.0, linewidth=2.5)
    ax.set_title(f"cluster {c} (n={n})", fontsize=10)
    ax.grid(True, alpha=0.2)

    # Full-population summary (not just the plotted sample)
    for i in idx:
        w = scaler.inverse_transform(raw_windows[i])
        re = np.linalg.norm(w[:, REACH_ERR], axis=-1)
        re_all.append(re.mean())
        trend_all.append(re[-1] - re[0])
        js_all.append(np.linalg.norm(w[:, QVEL], axis=-1).mean())
        me_all.append(np.linalg.norm(w[:, ACT], axis=-1).mean())
        tip = w[:, TIP_POS]
        td_all.append(np.linalg.norm(tip[-1] - tip[0]))
    summary_all[int(c)] = dict(
        n=int(n), reach_err=float(np.mean(re_all)), reach_err_trend=float(np.mean(trend_all)),
        joint_speed=float(np.mean(js_all)), muscle_effort=float(np.mean(me_all)),
        tip_disp=float(np.mean(td_all)),
    )

for ax in axes[5:]:
    ax.set_xlabel("timestep in 20-step window")
for ax in [axes[0], axes[5]]:
    ax.set_ylabel("reach error norm (m)")

fig.suptitle(
    "Reach-error magnitude by k-means cluster, all 10 clusters, reach_fixed_biased_100\n"
    "(10 example windows per cluster, thin lines; mean, bold line) -- supplement to Figure 3",
    fontsize=12,
)
plt.tight_layout(rect=[0, 0, 1, 0.93])
fpath = os.path.join(OUT_DIR, "fig3_supplement_all10clusters.png")
plt.savefig(fpath, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {fpath}")

print(f"\n{'cl':>3} {'n':>6} {'reach_err':>10} {'trend':>8} {'joint_spd':>10} {'muscle_eff':>11} {'tip_disp':>9}")
print("-" * 66)
for c in range(N_CLUSTERS):
    r = summary_all[c]
    print(f"{c:>3} {r['n']:>6} {r['reach_err']:>10.4f} {r['reach_err_trend']:>8.4f} "
          f"{r['joint_speed']:>10.4f} {r['muscle_effort']:>11.4f} {r['tip_disp']:>9.4f}")

with open(os.path.join(OUT_DIR, "fig3_supplement_all10_summary.json"), "w") as f:
    json.dump(summary_all, f, indent=2)
print("\nSaved: fig3_supplement_all10_summary.json")
