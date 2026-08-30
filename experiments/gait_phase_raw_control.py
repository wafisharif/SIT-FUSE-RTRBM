"""Control: checks whether k-means on raw (unencoded) kinematics recovers gait phase, to isolate encoder-specific vs task-level near-chance results."""
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from gait_phase_extract import DATA_DIR, SEQ_LEN, N_PHASE_BINS, build_scaler, collect_phase_intervals
from gait_phase_cluster_eval import hungarian_accuracy


def extract_raw(episodes, scaler):
    all_feat, all_phase_bins, all_episode_ids = [], [], []
    for ep_idx, (fpath, gpath, intervals) in enumerate(episodes):
        traj = np.load(fpath).astype(np.float32)
        traj_scaled = scaler.transform(traj)
        for (t_start, t_end) in intervals:
            span = t_end - t_start
            for t in range(t_start, t_end):
                phase = (t - t_start) / span
                bin_idx = min(int(phase * N_PHASE_BINS), N_PHASE_BINS - 1)
                all_feat.append(traj_scaled[t])
                all_phase_bins.append(bin_idx)
                all_episode_ids.append(ep_idx)
    return np.array(all_feat), np.array(all_phase_bins), np.array(all_episode_ids)


if __name__ == "__main__":
    scaler = build_scaler()
    episodes = collect_phase_intervals()
    feat, phase_bins, episode_ids = extract_raw(episodes, scaler)
    print(f"raw features: {feat.shape}")

    rng = np.random.RandomState(42)
    unique_eps = np.unique(episode_ids)
    held_out = set(rng.choice(unique_eps, size=int(0.3 * len(unique_eps)), replace=False))
    train_mask = np.array([e not in held_out for e in episode_ids])
    test_mask = ~train_mask

    for k in [4, 8]:
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        km.fit(feat[train_mask])
        test_pred = km.predict(feat[test_mask])
        acc = hungarian_accuracy(phase_bins[test_mask], test_pred)
        ari = adjusted_rand_score(phase_bins[test_mask], test_pred)
        nmi = normalized_mutual_info_score(phase_bins[test_mask], test_pred)
        print(f"raw features, k={k}: acc={acc:.4f} (chance={1/k:.4f}), ARI={ari:.4f}, NMI={nmi:.4f}")
