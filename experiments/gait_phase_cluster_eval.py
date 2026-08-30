"""Clusters per-timestep embeddings and scores against phase-bin ground truth (Hungarian accuracy, ARI, NMI); see notes/GAIT_PHASE_CLUSTERING_EVAL.md."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment


def hungarian_accuracy(y_true, y_pred):
    """Best matching between cluster ids and true labels via Hungarian assignment."""
    n_true = y_true.max() + 1
    n_pred = y_pred.max() + 1
    n = max(n_true, n_pred)
    cost = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cost[t, p] += 1
    row_ind, col_ind = linear_sum_assignment(-cost)
    matched = cost[row_ind, col_ind].sum()
    return matched / len(y_true)


def evaluate(name, npz_path, n_clusters=4, seed=42):
    data = np.load(npz_path)
    emb, phase_bins, episode_ids = data["embeddings"], data["phase_bins"], data["episode_ids"]

    rng = np.random.RandomState(seed)
    unique_eps = np.unique(episode_ids)
    held_out = set(rng.choice(unique_eps, size=int(0.3 * len(unique_eps)), replace=False))
    train_mask = np.array([e not in held_out for e in episode_ids])
    test_mask = ~train_mask

    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed)
    km.fit(emb[train_mask])
    train_pred = km.labels_
    test_pred = km.predict(emb[test_mask])

    train_acc = hungarian_accuracy(phase_bins[train_mask], train_pred)
    test_acc = hungarian_accuracy(phase_bins[test_mask], test_pred)
    test_ari = adjusted_rand_score(phase_bins[test_mask], test_pred)
    test_nmi = normalized_mutual_info_score(phase_bins[test_mask], test_pred)

    print(f"\n{name} (n_clusters={n_clusters}):")
    print(f"  train episodes={len(unique_eps)-len(held_out)}, test episodes={len(held_out)}")
    print(f"  train timesteps={train_mask.sum()}, test timesteps={test_mask.sum()}")
    print(f"  train acc (Hungarian): {train_acc:.4f}")
    print(f"  test  acc (Hungarian): {test_acc:.4f}  (chance level: {1/n_clusters:.4f})")
    print(f"  test  ARI:  {test_ari:.4f}")
    print(f"  test  NMI:  {test_nmi:.4f}")

    unique, counts = np.unique(test_pred, return_counts=True)
    print(f"  cluster usage: {dict(zip(unique.tolist(), counts.tolist()))}")

    return {"name": name, "train_acc": train_acc, "test_acc": test_acc,
            "test_ari": test_ari, "test_nmi": test_nmi}


if __name__ == "__main__":
    results = []
    for k in [4, 8]:
        results.append(evaluate("Bernoulli RTRBM", "experiments/gait_phase/bernoulli.npz", n_clusters=k))
        results.append(evaluate("RTVarianceGaussianRBM", "experiments/gait_phase/variance_gaussian.npz", n_clusters=k))

    print("\n" + "=" * 60)
    print("Summary:")
    for r in results:
        print(f"  {r['name']}: test_acc={r['test_acc']:.4f}, ARI={r['test_ari']:.4f}, NMI={r['test_nmi']:.4f}")
