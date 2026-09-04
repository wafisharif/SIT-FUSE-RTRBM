"""Full-scale real IMU sim-to-real check: PhysioNet gait dataset, subject-level split, checkpointed/resumable, evaluated by MSE + per-feature R^2 on held-out subjects."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import logging
logging.disable(logging.CRITICAL)

sys.path.insert(0, "experiments")
from imu_data_utils import load_and_scale_boundary_safe, split_imu_subjects

DATA_DIR = "data/imu_full"
OUT_DIR = "experiments/imu_full_training"
os.makedirs(OUT_DIR, exist_ok=True)

SEQ_LEN = 30
STRIDE = 30
N_VISIBLE = 66
N_HIDDEN = 64
BATCH_SIZE = 32
EPOCHS = 30
EPOCHS_PER_CALL = 7

split = split_imu_subjects(DATA_DIR)
print(f"Subjects: {split['n_total_subjects']} total -> "
      f"{len(split['train_subjects'])} train / {len(split['val_subjects'])} val / "
      f"{len(split['test_subjects'])} test")
print(f"Sessions: {len(split['train_files'])} train / {len(split['val_files'])} val / "
      f"{len(split['test_files'])} test")

# "variance" (RTVarianceGaussianRBM) needs StandardScaler, not MinMax -- see
# notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70. Bernoulli/fixed Gaussian keep
# MinMax, so we build both and route each model to its matching dataset.
minmax_scaler = MinMaxScaler()
std_scaler = StandardScaler()
for fpath in split["train_files"]:
    arr = np.load(fpath).astype(np.float32)
    minmax_scaler.partial_fit(arr)
    std_scaler.partial_fit(arr)

train_ds_minmax = load_and_scale_boundary_safe(split["train_files"], minmax_scaler, SEQ_LEN, STRIDE, do_shuffle=True)
val_ds_minmax = load_and_scale_boundary_safe(split["val_files"], minmax_scaler, SEQ_LEN, STRIDE, do_shuffle=False)
test_ds_minmax = load_and_scale_boundary_safe(split["test_files"], minmax_scaler, SEQ_LEN, STRIDE, do_shuffle=False)
train_ds_std = load_and_scale_boundary_safe(split["train_files"], std_scaler, SEQ_LEN, STRIDE, do_shuffle=True)
val_ds_std = load_and_scale_boundary_safe(split["val_files"], std_scaler, SEQ_LEN, STRIDE, do_shuffle=False)
test_ds_std = load_and_scale_boundary_safe(split["test_files"], std_scaler, SEQ_LEN, STRIDE, do_shuffle=False)
print(f"Windows (stride={STRIDE}): train={len(train_ds_minmax)}, val={len(val_ds_minmax)}, test={len(test_ds_minmax)}")


def get_model(model_type):
    if model_type == "bernoulli":
        from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
        return RTRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=0.01,
                     momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
    elif model_type == "gaussian":
        from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
        # learning_rate=0.01 (matches the small-scale EMG check) diverges at
        # this larger scale (66 visible x 30 timesteps vs 12 x 8): train MSE
        # climbed monotonically 25.8 -> 32.4 over 21 epochs instead of
        # decreasing. Lowered 10x, matching the more conservative rate
        # RTVarianceGaussianRBM already uses; re-verified below to actually
        # converge before trusting the result.
        return RTGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=0.001,
                              momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False,
                              normalize=False, input_normalize=False)
    elif model_type == "variance":
        from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
        return RTVarianceGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=0.005,
                                      momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
    raise ValueError(model_type)


def r2_per_feature(real, pred):
    """Per-feature R^2; near-constant channels (tiny ss_tot) are marked NaN instead of blowing up numerically."""
    r2s = []
    for f in range(real.shape[2]):
        y = real[:, :, f].ravel()
        yhat = pred[:, :, f].ravel()
        ss_res = np.sum((y - yhat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        rel_threshold = 1e-4 * np.sum(y ** 2)
        if ss_tot > max(1e-12, rel_threshold):
            r2s.append(1 - ss_res / ss_tot)
        else:
            r2s.append(float("nan"))
    return np.array(r2s)


def train_one_model(model_type):
    ckpt_path = os.path.join(OUT_DIR, f"{model_type}_checkpoint.pt")
    model = get_model(model_type)
    train_ds = train_ds_std if model_type == "variance" else train_ds_minmax

    history = []
    epochs_done = 0
    # Connected-folder mounts here don't allow unlink() (rm/os.remove fail
    # with EPERM); a checkpoint reset is done via truncation (`> file`)
    # instead, which leaves a 0-byte file that still passes os.path.exists.
    # Treat that -- or any other corrupt/unreadable checkpoint -- as "no
    # checkpoint" rather than crashing.
    if os.path.exists(ckpt_path) and os.path.getsize(ckpt_path) > 0:
        try:
            ckpt = torch.load(ckpt_path, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            history = ckpt["history"]
            epochs_done = ckpt["epochs_done"]
            if model_type == "variance" and epochs_done >= EPOCHS // 2:
                model.sigma.requires_grad_(True)
            print(f"  [{model_type}] resumed: {epochs_done}/{EPOCHS} epochs done.")
        except Exception as e:
            print(f"  [{model_type}] checkpoint unreadable ({e}); starting fresh.")
            history, epochs_done = [], 0

    remaining = EPOCHS - epochs_done
    if remaining <= 0:
        print(f"  [{model_type}] already complete ({epochs_done}/{EPOCHS}).")
        return model, history, True

    this_call = min(EPOCHS_PER_CALL, remaining)
    half = EPOCHS // 2

    if model_type == "variance":
        # Sigma warmup: freeze for first half of training (matches
        # real_emg_train_eval.py / walk RTVarianceGaussianRBM convention).
        start_epoch = epochs_done
        end_epoch = epochs_done + this_call
        if start_epoch < half:
            frozen_epochs = min(half, end_epoch) - start_epoch
            if frozen_epochs > 0:
                model.sigma.requires_grad_(False)
                model.fit(train_ds, batch_size=BATCH_SIZE, epochs=frozen_epochs)
                history += [float(m) for m in model.history["mse"]]
                epochs_done += frozen_epochs
            if end_epoch > half:
                model.sigma.requires_grad_(True)
                remaining_this_call = end_epoch - epochs_done
                if remaining_this_call > 0:
                    model.fit(train_ds, batch_size=BATCH_SIZE, epochs=remaining_this_call)
                    history += [float(m) for m in model.history["mse"]]
                    epochs_done += remaining_this_call
        else:
            model.sigma.requires_grad_(True)
            model.fit(train_ds, batch_size=BATCH_SIZE, epochs=this_call)
            history += [float(m) for m in model.history["mse"]]
            epochs_done += this_call
    else:
        model.fit(train_ds, batch_size=BATCH_SIZE, epochs=this_call)
        history += [float(m) for m in model.history["mse"]]
        epochs_done += this_call

    torch.save({"model_state": model.state_dict(), "history": history,
                "epochs_done": epochs_done}, ckpt_path)
    print(f"  [{model_type}] checkpoint saved: {epochs_done}/{EPOCHS} epochs done "
          f"(train MSE={history[-1]:.5g}).")
    return model, history, epochs_done >= EPOCHS


def main():
    all_done = True
    results = {}
    for model_type in ["bernoulli", "gaussian", "variance"]:
        print(f"\n=== {model_type} ===")
        model, history, done = train_one_model(model_type)
        if not done:
            all_done = False
            continue

        val_ds = val_ds_std if model_type == "variance" else val_ds_minmax
        test_ds = test_ds_std if model_type == "variance" else test_ds_minmax
        val_mse, val_probs = model.reconstruct(val_ds)
        test_mse, test_probs = model.reconstruct(test_ds)
        val_mse = val_mse.detach() if torch.is_tensor(val_mse) else val_mse
        test_mse = test_mse.detach() if torch.is_tensor(test_mse) else test_mse
        test_probs_np = test_probs.detach().numpy()
        real_test = test_ds.data_full
        r2 = r2_per_feature(real_test, test_probs_np)

        results[model_type] = {
            "train_mse_final": float(history[-1]),
            "val_mse": float(val_mse),
            "test_mse": float(test_mse),
            "test_r2_median": float(np.nanmedian(r2)),
            "test_r2_mean": float(np.nanmean(r2)),
            "test_r2_frac_negative": float(np.nanmean(r2 < 0)),
        }
        np.save(os.path.join(OUT_DIR, f"{model_type}_test_probs.npy"), test_probs_np)
        np.save(os.path.join(OUT_DIR, f"{model_type}_test_r2.npy"), r2)
        print(f"  [{model_type}] DONE. val_mse={val_mse:.5g} test_mse={test_mse:.5g} "
              f"median_R2={np.nanmedian(r2):.4f} mean_R2={np.nanmean(r2):.4f} "
              f"frac_R2<0={np.nanmean(r2 < 0):.3f}")

    if all_done:
        with open(os.path.join(OUT_DIR, "results_summary.json"), "w") as f:
            json.dump({
                "split": {k: v for k, v in split.items() if k != "train_files" and k != "val_files" and k != "test_files"},
                "n_train_windows": len(train_ds_minmax), "n_val_windows": len(val_ds_minmax), "n_test_windows": len(test_ds_minmax),
                "seq_len": SEQ_LEN, "stride": STRIDE, "n_visible": N_VISIBLE, "n_hidden": N_HIDDEN,
                "results": results,
            }, f, indent=2)
        print("\n" + "=" * 60)
        print("ALL MODELS COMPLETE. Summary:")
        for mt, r in results.items():
            print(f"  {mt}: test MSE={r['test_mse']:.5g}, median R2={r['test_r2_median']:.4f}, "
                  f"mean R2={r['test_r2_mean']:.4f}, frac R2<0={r['test_r2_frac_negative']:.3f}")
        print("=" * 60)
    else:
        print("\nNot all models complete yet -- re-run this script to continue.")


if __name__ == "__main__":
    main()
