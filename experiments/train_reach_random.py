"""Checkpointed/resumable training for all three model types on reach_random_1000; R^2 is computed separately by reach_random_eval.py."""
import argparse
import os

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import logging
logging.disable(logging.CRITICAL)

from reach_data_utils import load_and_scale_boundary_safe, split_reach_files

DATA_DIR = "data/reach_random_1000"
SEQ_LEN = 20
N_VISIBLE = 80  # confirmed via env.observation_space, myosuite version drift (not 78)
N_HIDDEN = 64
BATCH_SIZE = 32
EPOCHS = 20
EPOCHS_PER_CALL = 6
WARMUP_EPOCHS = 10  # variance model: half warmup / half full, scaled down from 15/15 to match EPOCHS=20


def get_model(model_type):
    if model_type == "bernoulli":
        from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
        return RTRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=0.001,
                     momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
    elif model_type == "gaussian":
        from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM
        return RTGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=0.001,
                              momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False,
                              normalize=False, input_normalize=False)
    elif model_type == "variance":
        from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM
        return RTVarianceGaussianRBM(n_visible=N_VISIBLE, n_hidden=N_HIDDEN, steps=1, learning_rate=0.001,
                                      momentum=0.0, decay=0.0, temperature=1.0, use_gpu=False)
    raise ValueError(model_type)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", choices=["bernoulli", "gaussian", "variance"], required=True)
    args = parser.parse_args()

    out_dir = f"experiments/reach_random_training_{args.model_type}"
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "checkpoint.pt")

    train_files, val_files, test_files, n_total = split_reach_files(DATA_DIR, SEQ_LEN)
    # Capped at 150 train episodes (from 547 eligible): at ~132 windows/episode
    # this keeps per-epoch cost comparable to the walk_1000 runs (~20k windows).
    # Full 1000-episode set remains on disk for a later full-scale pass.
    train_files = train_files[:150]
    val_files = val_files[:40]
    print(f"{n_total} total episodes, {len(train_files)+len(val_files)+len(test_files)} eligible "
          f"(length>=seq_len={SEQ_LEN})")
    print(f"Split (capped): {len(train_files)} train / {len(val_files)} val / {len(test_files)} test")

    # RTVarianceGaussianRBM ("variance") needs zero-mean/unit-variance data for
    # its learned per-feature sigma to actually differentiate across channels --
    # MinMax-to-[0,1] left sigma converging to a near-uniform band regardless of
    # true per-channel variance, which tanked R^2 (see
    # notes/MSE_VS_R2_MODEL_COMPARISON.md, task #70). Bernoulli and fixed-variance
    # Gaussian are unaffected by this and keep MinMax.
    scaler = StandardScaler() if args.model_type == "variance" else MinMaxScaler()
    for fpath in train_files:
        scaler.partial_fit(np.load(fpath).astype(np.float32))

    train_ds, _ = load_and_scale_boundary_safe(train_files, scaler, SEQ_LEN, do_shuffle=True, seed=42)
    val_ds, _ = load_and_scale_boundary_safe(val_files, scaler, SEQ_LEN, do_shuffle=False)
    print(f"Train sequences: {len(train_ds)}, Val sequences: {len(val_ds)}")

    model = get_model(args.model_type)

    history = []
    epochs_done = 0
    phase = "warmup" if args.model_type == "variance" else None
    phase_epochs_done = 0

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        history = ckpt["history"]
        epochs_done = ckpt["epochs_done"]
        if args.model_type == "variance":
            phase = ckpt["phase"]
            phase_epochs_done = ckpt["phase_epochs_done"]
        print(f"Resumed: {epochs_done}/{EPOCHS} epochs done"
              + (f", phase={phase} ({phase_epochs_done})" if phase else ""))

    if args.model_type == "variance":
        model.sigma.requires_grad_(phase == "full")
        phase_total = WARMUP_EPOCHS if phase == "warmup" else (EPOCHS - WARMUP_EPOCHS)
        remaining = phase_total - phase_epochs_done
        if remaining > 0:
            this_call = min(EPOCHS_PER_CALL, remaining)
            print(f"Phase '{phase}': epoch {phase_epochs_done+1}-{phase_epochs_done+this_call}/{phase_total} "
                  f"(sigma.requires_grad={model.sigma.requires_grad})")
            model.fit(train_ds, batch_size=BATCH_SIZE, epochs=this_call)
            history += [float(m) for m in model.history["mse"]]
            phase_epochs_done += this_call
            epochs_done += this_call
            if phase == "warmup" and phase_epochs_done >= WARMUP_EPOCHS:
                print(f"Warmup done, sigma mean={model.sigma.mean().item():.4f}")
                phase = "full"
                phase_epochs_done = 0
            torch.save({"model_state": model.state_dict(), "history": history, "epochs_done": epochs_done,
                        "phase": phase, "phase_epochs_done": phase_epochs_done}, ckpt_path)
            print(f"Checkpoint saved: {epochs_done}/{EPOCHS} total, phase={phase} ({phase_epochs_done})")
    else:
        remaining = EPOCHS - epochs_done
        if remaining > 0:
            this_call = min(EPOCHS_PER_CALL, remaining)
            print(f"Training epochs {epochs_done+1}-{epochs_done+this_call} of {EPOCHS}...")
            model.fit(train_ds, batch_size=BATCH_SIZE, epochs=this_call)
            history += [float(m) for m in model.history["mse"]]
            epochs_done += this_call
            torch.save({"model_state": model.state_dict(), "history": history, "epochs_done": epochs_done}, ckpt_path)
            print(f"Checkpoint saved: {epochs_done}/{EPOCHS} epochs done.")

    if epochs_done < EPOCHS:
        print(f"\nNot done yet ({epochs_done}/{EPOCHS}). Re-run to continue.")
    else:
        print(f"\nAll {EPOCHS} epochs complete. Final train MSE: {history[-1]:.4f}")
        val_mse, val_probs = model.reconstruct(val_ds)
        print(f"Val MSE: {val_mse.item():.4f}")
        np.save(os.path.join(out_dir, "val_probs.npy"), val_probs.detach().numpy())
        np.save(os.path.join(out_dir, "mse_history.npy"), np.array(history))
        if args.model_type == "variance":
            np.save(os.path.join(out_dir, "sigma_final.npy"), model.sigma.detach().numpy())


if __name__ == "__main__":
    main()
