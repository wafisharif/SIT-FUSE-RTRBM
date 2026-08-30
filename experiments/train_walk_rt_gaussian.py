"""Checkpointed/resumable -- see train_walk_rtrbm.py header for why."""
from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import torch
import os
import logging
logging.disable(logging.CRITICAL)

matplotlib.use("Agg")

from walk_data_utils import load_and_scale_boundary_safe, split_walk_files

DATA_DIR = "data/walk_1000"
OUT_DIR = "experiments/walk_training_gaussian_fixed"  # superseded walk_training_gaussian/:
                  # that run used RTGaussianRBM's buggy gibbs_sampling (fixed in
                  # rt_gaussian_rbm.py -- see notes/GAUSSIAN_RECONSTRUCT_METRIC.md)
SEQ_LEN = 30
N_VISIBLE = 152
N_HIDDEN = 128
BATCH_SIZE = 32
EPOCHS = 30
EPOCHS_PER_CALL = 4
LR = 0.01
os.makedirs(OUT_DIR, exist_ok=True)
CKPT = os.path.join(OUT_DIR, "checkpoint.pt")

train_files, val_files, test_files, n_total = split_walk_files(DATA_DIR, SEQ_LEN)
print(f"{n_total} total episodes, {len(train_files)+len(val_files)+len(test_files)} "
      f"eligible (length>=seq_len={SEQ_LEN})")
print(f"Split: {len(train_files)} train / {len(val_files)} val / {len(test_files)} test episodes")

scaler = MinMaxScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))

train_ds, _ = load_and_scale_boundary_safe(train_files, scaler, SEQ_LEN, do_shuffle=True)
val_ds, _ = load_and_scale_boundary_safe(val_files, scaler, SEQ_LEN, do_shuffle=False)
print(f"Train sequences: {len(train_ds)}, Val sequences: {len(val_ds)}")

# normalize=False: data is already MinMax-scaled externally (above), matching
# the project's documented default (memory.md: "default to global min-max
# scaling done during preprocessing, with normalize=False passed to existing
# Gaussian-based classes"). The reach-task precedent script
# (train_reach_rt_gaussian.py) passes normalize=True despite its own comment
# saying it shouldn't -- i.e. it double-normalizes (per-batch mean/std on
# top of already-[0,1]-scaled data). Worth flagging: that mismatch is a
# plausible contributor to the flat-line failure recorded for fixed-variance
# Gaussian in the TMLR results (MSE 1470), not yet confirmed as the cause.
model = RTGaussianRBM(
    n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1,
    learning_rate=LR, momentum=0.0, decay=0.0, temperature=1.0,
    use_gpu=False, normalize=False,
)

history = []
epochs_done = 0
if os.path.exists(CKPT):
    ckpt = torch.load(CKPT, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    history = ckpt["history"]
    epochs_done = ckpt["epochs_done"]
    print(f"Resumed from checkpoint: {epochs_done}/{EPOCHS} epochs done.")

remaining = EPOCHS - epochs_done
if remaining > 0:
    this_call = min(EPOCHS_PER_CALL, remaining)
    print(f"\nTraining epochs {epochs_done+1}-{epochs_done+this_call} of {EPOCHS}...")
    model.fit(train_ds, batch_size=BATCH_SIZE, epochs=this_call)
    history += [float(m) for m in model.history["mse"]]
    epochs_done += this_call
    torch.save({"model_state": model.state_dict(), "history": history,
                "epochs_done": epochs_done}, CKPT)
    print(f"Checkpoint saved: {epochs_done}/{EPOCHS} epochs done.")

if epochs_done < EPOCHS:
    print(f"\nNot done yet ({epochs_done}/{EPOCHS}). Re-run this script to continue.")
else:
    train_mse_history = history
    print(f"\nAll {EPOCHS} epochs complete. Final train MSE: {train_mse_history[-1]:.4f}")

    print("\nReconstructing on validation split...")
    val_mse, val_probs = model.reconstruct(val_ds)
    np.save(os.path.join(OUT_DIR, "val_probs.npy"), val_probs.detach().numpy())
    np.save(os.path.join(OUT_DIR, "mse_history.npy"), np.array(train_mse_history))
    print(f"Val reconstruction MSE: {val_mse:.4f}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, EPOCHS + 1), train_mse_history, color="darkorange", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_title(f"RTGaussianRBM (fixed variance) Training MSE — myoLeg walking\n"
                 f"(n_visible={N_VISIBLE}, n_hidden={N_HIDDEN}, seq_len={SEQ_LEN}, normalize=False)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_mse.png"), dpi=120)
    plt.close()
    print("Saved: training_mse.png")

    N_TO_PLOT = 3
    N_FEAT_TO_SHOW = 4
    fig, axes = plt.subplots(N_TO_PLOT, N_FEAT_TO_SHOW, figsize=(14, 8))
    fig.suptitle("Real vs Reconstructed sequences (val split)\nBlue = real, Orange = reconstructed", fontsize=11)
    for seq_idx in range(N_TO_PLOT):
        real_seq, _ = val_ds[seq_idx]
        recon_probs = val_probs[seq_idx].detach().numpy()
        for feat_idx in range(N_FEAT_TO_SHOW):
            ax = axes[seq_idx, feat_idx]
            ax.plot(real_seq[:, feat_idx], color="steelblue", label="real" if feat_idx == 0 else "")
            ax.plot(recon_probs[:, feat_idx], color="darkorange", linestyle="--", label="recon" if feat_idx == 0 else "")
            ax.set_title(f"Seq {seq_idx}, feat {feat_idx}", fontsize=8)
            ax.tick_params(labelsize=7)
            if feat_idx == 0 and seq_idx == 0:
                ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "real_vs_reconstructed.png"), dpi=120)
    plt.close()
    print("Saved: real_vs_reconstructed.png")

    print(f"\n{'='*50}")
    print("RTGaussianRBM (fixed variance) training complete.")
    print(f"  Train MSE (final epoch): {train_mse_history[-1]:.4f}")
    print(f"  Train MSE (first epoch): {train_mse_history[0]:.4f}")
    print(f"  MSE improvement:         {train_mse_history[0] - train_mse_history[-1]:.4f}")
    print(f"  Val reconstruction MSE:  {val_mse:.4f}")
    print(f"  Plots saved to:          {OUT_DIR}/")
    print(f"{'='*50}")
