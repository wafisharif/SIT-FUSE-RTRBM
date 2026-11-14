"""Regenerates Fig 3 (cluster examples) from the dev-repo pipeline, matching
the SAME clustering used for the primary numbers in the migration doc and
fig2_pca.png (cached trainval_embeddings.npy, KMeans k=10 n_init=20 seed=42).
Rebuilds the raw (unscaled) windows deterministically -- same file split,
same windowing, same order as dev_repo_pipeline.py's Stage 2 -- with NO
retraining (windowing + a KMeans refit only).

Layout: 3 rows (the three largest clusters) x 4 columns (reach-error
magnitude, joint speed, muscle effort, tip displacement from window start),
each cell showing several real example window traces plus their mean --
mirrors main.tex's caption ("N windows from each of the three largest
clusters (rows), shown across four observation channels (columns)").
"""
import glob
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
N_EXAMPLES = 5  # matches main.tex caption "five windows from each cluster"

# Channel layout verified against the live myoArmReachFixed-v0 env
# (obs_keys = ['qpos', 'qvel', 'tip_pos', 'reach_err', 'act']):
QPOS = slice(0, 20)
QVEL = slice(20, 40)
TIP_POS = slice(40, 43)
REACH_ERR = slice(43, 46)
ACT = slice(46, 80)

all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
print(f"Found {len(all_files)} episodes in {DATA_DIR}")

np.random.seed(SEED)
indices = np.random.permutation(len(all_files))
n_train = int(len(all_files) * 0.70)
n_val = int(len(all_files) * 0.85)
train_files = [all_files[i] for i in indices[:n_train]]
val_files = [all_files[i] for i in indices[n_train:n_val]]
print(f"train: {len(train_files)}  val: {len(val_files)}")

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
        seqs = _window_single_trial(ep, SEQ_LEN)
        all_sequences.append(seqs)
    return np.concatenate(all_sequences, axis=0)

# Same order as dev_repo_pipeline.py Stage 2's build_dataset(train_files + val_files, do_shuffle=False)
raw_windows = build_raw_windows(train_files + val_files)
print(f"raw_windows: {raw_windows.shape}")

embeddings = np.load(os.path.join(HERE, "dev_repo_100_B", "trainval_embeddings.npy"))
assert len(embeddings) == len(raw_windows), (len(embeddings), len(raw_windows))

km = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
assignments = km.fit_predict(embeddings)
unique, counts = np.unique(assignments, return_counts=True)
order = np.argsort(-counts)
top3 = unique[order][:3]
top3_counts = counts[order][:3]
print(f"three largest clusters: {list(zip(top3.tolist(), top3_counts.tolist()))}")

CHANNELS = [
    ("reach error norm (m)", REACH_ERR, "norm"),
    ("joint speed norm", QVEL, "norm"),
    ("muscle effort norm", ACT, "norm"),
    ("tip displacement from t=0 (m)", TIP_POS, "disp_from_start"),
]


def extract_channel(window_unscaled, sl, kind):
    vals = window_unscaled[:, sl]
    if kind == "norm":
        return np.linalg.norm(vals, axis=-1)
    elif kind == "disp_from_start":
        return np.linalg.norm(vals - vals[0], axis=-1)
    raise ValueError(kind)


fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
rng = np.random.default_rng(SEED)
cmap = plt.get_cmap("tab10")

for row, (c, n) in enumerate(zip(top3, top3_counts)):
    idx = np.where(assignments == c)[0]
    sample_idx = rng.choice(idx, size=min(N_EXAMPLES, len(idx)), replace=False)
    color = cmap(int(c))

    for col, (label, sl, kind) in enumerate(CHANNELS):
        ax = axes[row, col]
        curves = []
        for i in sample_idx:
            w = scaler.inverse_transform(raw_windows[i])
            curve = extract_channel(w, sl, kind)
            curves.append(curve)
            ax.plot(curve, color=color, alpha=0.35, linewidth=1)
        mean_curve = np.mean(curves, axis=0)
        ax.plot(mean_curve, color=color, alpha=1.0, linewidth=2.5)
        ax.grid(True, alpha=0.2)
        if row == 0:
            ax.set_title(label, fontsize=10)
        if col == 0:
            ax.set_ylabel(f"cluster {c}\n(n={n})", fontsize=10)
        if row == 2:
            ax.set_xlabel("timestep in 20-step window")

fig.suptitle(
    "Five example windows from each of the three largest clusters (rows),\n"
    "across four observation-derived channels (columns); bold line is the per-cell mean",
    fontsize=12,
)
plt.tight_layout(rect=[0, 0, 1, 0.93])
fpath = os.path.join(OUT_DIR, "fig3_cluster_examples.png")
plt.savefig(fpath, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {fpath}")

# ── Per-cluster summary stats for the three largest, full population ───────
print("\ncluster  n     reach_err  joint_spd  muscle_eff  tip_disp")
summary_rows = {}
for c, n in zip(top3, top3_counts):
    idx = np.where(assignments == c)[0]
    re_vals, js_vals, me_vals, td_vals = [], [], [], []
    re_trend = []
    for i in idx:
        w = scaler.inverse_transform(raw_windows[i])
        re = np.linalg.norm(w[:, REACH_ERR], axis=-1)
        re_vals.append(re.mean())
        re_trend.append(re[-1] - re[0])
        js_vals.append(np.linalg.norm(w[:, QVEL], axis=-1).mean())
        me_vals.append(np.linalg.norm(w[:, ACT], axis=-1).mean())
        tip = w[:, TIP_POS]
        td_vals.append(np.linalg.norm(tip[-1] - tip[0]))
    summary_rows[int(c)] = dict(
        n=int(n), reach_err=float(np.mean(re_vals)), reach_err_trend=float(np.mean(re_trend)),
        joint_speed=float(np.mean(js_vals)), muscle_effort=float(np.mean(me_vals)),
        tip_disp=float(np.mean(td_vals)),
    )
    r = summary_rows[int(c)]
    print(f"{c:>7}  {n:<5} {r['reach_err']:>9.4f}  {r['joint_speed']:>9.4f}  "
          f"{r['muscle_effort']:>10.4f}  {r['tip_disp']:>8.4f}  (trend {r['reach_err_trend']:+.4f})")

# Global reference for "above/below average" language
all_re, all_js, all_me = [], [], []
for i in range(len(raw_windows)):
    w = scaler.inverse_transform(raw_windows[i])
    all_re.append(np.linalg.norm(w[:, REACH_ERR], axis=-1).mean())
    all_js.append(np.linalg.norm(w[:, QVEL], axis=-1).mean())
    all_me.append(np.linalg.norm(w[:, ACT], axis=-1).mean())
print(f"\nALL (n={len(raw_windows)}): reach_err={np.mean(all_re):.4f}  "
      f"joint_spd={np.mean(all_js):.4f}  muscle_eff={np.mean(all_me):.4f}")

import json
with open(os.path.join(OUT_DIR, "fig3_cluster_summary.json"), "w") as f:
    json.dump({"top3": summary_rows, "all_mean": {
        "reach_err": float(np.mean(all_re)), "joint_speed": float(np.mean(all_js)),
        "muscle_effort": float(np.mean(all_me)),
    }}, f, indent=2)
print("Saved: fig3_cluster_summary.json")
