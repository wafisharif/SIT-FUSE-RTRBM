"""Checkpointed/resumable -- see train_walk_rtrbm.py header for why."""
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
from sklearn.preprocessing import StandardScaler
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
OUT_DIR = "experiments/walk_training_variance"
SEQ_LEN = 30
N_VISIBLE = 152
N_HIDDEN = 128
BATCH_SIZE = 32
WARMUP_EPOCHS = 15   # sigma frozen (per Cho et al. 2011)
FULL_EPOCHS = 15    # sigma unfrozen; class clamps sigma to [0.1, 10.0]
EPOCHS_PER_CALL = 4
LR = 0.001
os.makedirs(OUT_DIR, exist_ok=True)
CKPT = os.path.join(OUT_DIR, "checkpoint.pt")

train_files, val_files, test_files, n_total = split_walk_files(DATA_DIR, SEQ_LEN)
print(f"{n_total} total episodes, {len(train_files)+len(val_files)+len(test_files)} "
      f"eligible (length>=seq_len={SEQ_LEN})")
print(f"Split: {len(train_files)} train / {len(val_files)} val / {len(test_files)} test episodes")

# StandardScaler, not MinMax: RTVarianceGaussianRBM's learned per-feature sigma
# needs zero-mean/unit-variance data to actually differentiate across channels
# -- see notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70.
scaler = StandardScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))

train_ds, _ = load_and_scale_boundary_safe(train_files, scaler, SEQ_LEN, do_shuffle=True)
val_ds, _ = load_and_scale_boundary_safe(val_files, scaler, SEQ_LEN, do_shuffle=False)
print(f"Train: {len(train_ds)} sequences, Val: {len(val_ds)} sequences")

model = RTVarianceGaussianRBM(
    n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1,
    learning_rate=LR, momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False,
)

history = []
phase = "warmup"
phase_epochs_done = 0
if os.path.exists(CKPT):
    ckpt = torch.load(CKPT, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    history = ckpt["history"]
    phase = ckpt["phase"]
    phase_epochs_done = ckpt["phase_epochs_done"]
    print(f"Resumed: phase={phase}, {phase_epochs_done} epochs done in this phase, "
          f"{len(history)} total epochs recorded.")

model.sigma.requires_grad_(phase == "full")

phase_total = WARMUP_EPOCHS if phase == "warmup" else FULL_EPOCHS
remaining_in_phase = phase_total - phase_epochs_done

if remaining_in_phase > 0:
    this_call = min(EPOCHS_PER_CALL, remaining_in_phase)
    print(f"\nPhase '{phase}': training epoch {phase_epochs_done+1}-{phase_epochs_done+this_call} "
          f"of {phase_total} (sigma.requires_grad={model.sigma.requires_grad})...")
    model.fit(train_ds, batch_size=BATCH_SIZE, epochs=this_call)
    history += [float(m) for m in model.history["mse"]]
    phase_epochs_done += this_call

    if phase == "warmup" and phase_epochs_done >= WARMUP_EPOCHS:
        print(f"Warmup complete ({phase_epochs_done}/{WARMUP_EPOCHS}). "
              f"Sigma mean after warmup (should still be ~1.0): {model.sigma.mean().item():.4f}")
        phase = "full"
        phase_epochs_done = 0

    torch.save({"model_state": model.state_dict(), "history": history,
                "phase": phase, "phase_epochs_done": phase_epochs_done}, CKPT)
    print(f"Checkpoint saved: phase={phase}, {phase_epochs_done} epochs done in phase.")

done = (phase == "full" and phase_epochs_done >= FULL_EPOCHS)

if not done:
    print(f"\nNot done yet. Re-run this script to continue.")
else:
    all_history = history
    warmup_history = all_history[:WARMUP_EPOCHS]
    print(f"\nAll {WARMUP_EPOCHS + FULL_EPOCHS} epochs complete "
          f"({WARMUP_EPOCHS} warmup + {FULL_EPOCHS} full).")
    print(f"Full training final MSE: {all_history[-1]:.4f}")
    print(f"Sigma after full training: min={model.sigma.min().item():.4f}, "
          f"max={model.sigma.max().item():.4f}, mean={model.sigma.mean().item():.4f}")

    print("\nReconstructing on val split...")
    val_mse, val_probs = model.reconstruct(val_ds)
    print(f"Val MSE: {val_mse:.4f}")
    np.save(os.path.join(OUT_DIR, "val_probs.npy"), val_probs.detach().numpy())
    np.save(os.path.join(OUT_DIR, "mse_history.npy"), np.array(all_history))
    np.save(os.path.join(OUT_DIR, "sigma_final.npy"), model.sigma.detach().numpy())

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(all_history) + 1), all_history, color="green", linewidth=2)
    ax.axvline(x=WARMUP_EPOCHS, color="gray", linestyle="--", alpha=0.7,
               label=f"sigma unfrozen (epoch {WARMUP_EPOCHS})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_title(f"RTVarianceGaussianRBM Training MSE — myoLeg walking\n"
                 f"(n_visible={N_VISIBLE}, n_hidden={N_HIDDEN}, seq_len={SEQ_LEN}, lr={LR})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_mse_variance.png"), dpi=120)
    plt.close()
    print("Saved: training_mse_variance.png")

    fig, ax = plt.subplots(figsize=(12, 4))
    sigma_vals = model.sigma.detach().numpy()
    ax.bar(range(N_VISIBLE), sigma_vals, color="green", alpha=0.7)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5, label="initial sigma=1.0")
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Learned sigma")
    ax.set_title("Learned per-feature sigma — RTVarianceGaussianRBM (walking)\n"
                 "Lower sigma = model more confident about this feature's value")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "learned_sigma.png"), dpi=120)
    plt.close()
    print("Saved: learned_sigma.png")

    N_TO_PLOT = 3
    N_FEAT_SHOW = 4
    fig, axes = plt.subplots(N_TO_PLOT, N_FEAT_SHOW, figsize=(14, 8))
    fig.suptitle("Real vs Reconstructed — RTVarianceGaussianRBM (walk val split)\n"
                 "Blue = real, Orange = reconstructed (no normalization needed)", fontsize=11)
    for seq_idx in range(N_TO_PLOT):
        real_seq, _ = val_ds[seq_idx]
        recon = val_probs[seq_idx].detach().numpy()
        for feat_idx in range(N_FEAT_SHOW):
            ax = axes[seq_idx, feat_idx]
            ax.plot(real_seq[:, feat_idx], color="steelblue", label="real" if feat_idx == 0 else "")
            ax.plot(recon[:, feat_idx], color="darkorange", linestyle="--", label="recon" if feat_idx == 0 else "")
            ax.set_title(f"Seq {seq_idx}, feat {feat_idx}", fontsize=8)
            ax.tick_params(labelsize=7)
            if feat_idx == 0 and seq_idx == 0:
                ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "real_vs_reconstructed_variance.png"), dpi=120)
    plt.close()
    print("Saved: real_vs_reconstructed_variance.png")

    print(f"\n{'='*50}")
    print("RTVarianceGaussianRBM training complete.")
    print(f"  Warmup MSE (epoch 1):      {warmup_history[0]:.4f}")
    print(f"  Warmup MSE (final):        {warmup_history[-1]:.4f}")
    print(f"  Full training MSE (final): {all_history[-1]:.4f}")
    print(f"  Val reconstruction MSE:    {val_mse:.4f}")
    print(f"  Learned sigma range:       [{sigma_vals.min():.4f}, {sigma_vals.max():.4f}]")
    print(f"  Plots saved to:            {OUT_DIR}/")
    print(f"{'='*50}")
