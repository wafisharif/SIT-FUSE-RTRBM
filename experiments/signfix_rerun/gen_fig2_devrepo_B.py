"""Regenerates Fig 2 (PCA scatter) from the dev-repo pipeline's cached
embeddings (experiments/signfix_rerun/dev_repo_100_B/trainval_embeddings.npy), which is the
PRIMARY source for the 56.3% PC1 number quoted in the migration doc and
main.tex. Refits KMeans (k=10, n_init=20, seed=42) and PCA on the cached
embeddings -- no retraining, no re-encoding, just a clean single-panel replot
matching main.tex's actual caption wording.
"""
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "paper_figures_B")
os.makedirs(OUT_DIR, exist_ok=True)

embeddings = np.load(os.path.join(HERE, "dev_repo_100_B", "trainval_embeddings.npy"))
print(f"embeddings: {embeddings.shape}")

km = KMeans(n_clusters=10, n_init=20, random_state=42)
assignments = km.fit_predict(embeddings)
unique, counts = np.unique(assignments, return_counts=True)
print(f"clusters used: {len(unique)}/10")
print(f"cluster sizes: {dict(zip(unique.tolist(), counts.tolist()))}")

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
