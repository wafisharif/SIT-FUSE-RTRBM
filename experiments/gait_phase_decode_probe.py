"""Linear-decoding alternative to clustering: regresses embeddings onto (sin, cos) of gait phase and reports R^2, since phase is circular."""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


def circular_targets(phase_bins, n_bins):
    # bin index -> approximate phase angle at bin center
    phase = (phase_bins + 0.5) / n_bins
    angle = 2 * np.pi * phase
    return np.stack([np.sin(angle), np.cos(angle)], axis=1)


def evaluate_decode(name, features, phase_bins, episode_ids, n_bins=4, seed=42):
    targets = circular_targets(phase_bins, n_bins)

    rng = np.random.RandomState(seed)
    unique_eps = np.unique(episode_ids)
    held_out = set(rng.choice(unique_eps, size=int(0.3 * len(unique_eps)), replace=False))
    train_mask = np.array([e not in held_out for e in episode_ids])
    test_mask = ~train_mask

    reg = LinearRegression()
    reg.fit(features[train_mask], targets[train_mask])
    pred = reg.predict(features[test_mask])

    r2_sin = r2_score(targets[test_mask, 0], pred[:, 0])
    r2_cos = r2_score(targets[test_mask, 1], pred[:, 1])

    # circular error: angular distance between predicted and true phase angle
    true_angle = np.arctan2(targets[test_mask, 0], targets[test_mask, 1])
    pred_angle = np.arctan2(pred[:, 0], pred[:, 1])
    diff = np.angle(np.exp(1j * (pred_angle - true_angle)))
    mean_abs_error_frac = np.mean(np.abs(diff)) / (2 * np.pi)  # as a fraction of full cycle

    # baseline: what a "no information" predictor achieves (predicts the
    # train-set mean direction for everyone) -- circular equivalent of R^2=0
    baseline_pred = np.tile(targets[train_mask].mean(axis=0), (test_mask.sum(), 1))
    baseline_angle = np.arctan2(baseline_pred[:, 0], baseline_pred[:, 1])
    baseline_diff = np.angle(np.exp(1j * (baseline_angle - true_angle)))
    baseline_error_frac = np.mean(np.abs(baseline_diff)) / (2 * np.pi)

    print(f"{name}: R2(sin)={r2_sin:.4f} R2(cos)={r2_cos:.4f} "
          f"mean_angular_error={mean_abs_error_frac:.3f} cycles "
          f"(no-info baseline={baseline_error_frac:.3f} cycles)")
    return {"name": name, "r2_sin": r2_sin, "r2_cos": r2_cos,
            "angular_error_frac": mean_abs_error_frac, "baseline_error_frac": baseline_error_frac}


if __name__ == "__main__":
    from gait_phase_extract import N_PHASE_BINS

    print("=== Learned embeddings ===")
    for name, path in [("Bernoulli RTRBM", "experiments/gait_phase/bernoulli.npz"),
                        ("RTVarianceGaussianRBM", "experiments/gait_phase/variance_gaussian.npz")]:
        d = np.load(path)
        evaluate_decode(name, d["embeddings"], d["phase_bins"], d["episode_ids"], n_bins=N_PHASE_BINS)

    print("\n=== Raw kinematic features (control) ===")
    from gait_phase_raw_control import extract_raw
    from gait_phase_extract import build_scaler, collect_phase_intervals
    scaler = build_scaler()
    episodes = collect_phase_intervals()
    feat, phase_bins, episode_ids = extract_raw(episodes, scaler)
    evaluate_decode("Raw kinematics (152-dim)", feat, phase_bins, episode_ids, n_bins=N_PHASE_BINS)
