"""Regenerates Fig 4 (silhouette + inertia vs k) from the confirmed k-sweep in
experiments/signfix_rerun/dev_repo_100_B/summary.json. Pure replot -- no retraining, no new
clustering, just the already-computed k=2..20 sweep for reach_fixed_biased_100.
"""
import json
import os

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY_PATH = os.path.join(HERE, "dev_repo_100_B", "summary.json")
OUT_DIR = os.path.join(HERE, "paper_figures_B")
os.makedirs(OUT_DIR, exist_ok=True)

with open(SUMMARY_PATH) as f:
    summary = json.load(f)

sweep = summary["k_sweep"]
k = sweep["k"]
silhouette = sweep["silhouette"]
inertia = sweep["inertia"]

fig, ax1 = plt.subplots(figsize=(7, 5))

color1 = "tab:blue"
ax1.set_xlabel("$k$ (number of clusters)")
ax1.set_ylabel("Silhouette score", color=color1)
ax1.plot(k, silhouette, color=color1, marker="o", markersize=4, linewidth=1.5)
ax1.tick_params(axis="y", labelcolor=color1)
ax1.set_xticks(k)
ax1.grid(True, alpha=0.2)

ax2 = ax1.twinx()
color2 = "tab:orange"
ax2.set_ylabel("Inertia (within-cluster SSE)", color=color2)
ax2.plot(k, inertia, color=color2, marker="s", markersize=4, linewidth=1.5)
ax2.tick_params(axis="y", labelcolor=color2)

ax1.axvline(x=10, color="red", linestyle="--", linewidth=1, alpha=0.7)

plt.title("Silhouette score and inertia vs. $k$, reach\\_fixed\\_biased\\_100")
fig.tight_layout()

fpath = os.path.join(OUT_DIR, "fig4_cluster_analysis.png")
plt.savefig(fpath, dpi=150, bbox_inches="tight")
plt.close()

print(f"Saved: {fpath}")
print(f"k range: {k[0]}-{k[-1]}")
print(f"silhouette: {silhouette[0]:.4f} (k={k[0]}) -> {silhouette[-1]:.4f} (k={k[-1]})")
print(f"silhouette at k=10: {silhouette[k.index(10)]:.4f}")
print(f"inertia: {inertia[0]:.1f} (k={k[0]}) -> {inertia[-1]:.1f} (k={k[-1]})")

# Elbow check: largest second-difference drop in inertia
import numpy as np
inertia_arr = np.array(inertia)
diffs = np.diff(inertia_arr)
diffs2 = np.diff(diffs)
elbow_idx = np.argmax(diffs2) + 1  # index into k array
print(f"candidate elbow (max curvature) at k={k[elbow_idx]}")
