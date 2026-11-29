"""Batch 22 (PREREGISTRATION_22): train canon_wp1 / w0 RTRBMs on input R3 (right hip, knee, ankle flexion).
Same settings as cm_run.run_job's RBM branch (30 epochs, sigma frozen 15, lr 0.3, batch 32, 64 hidden, grad clip 1,
sampled negative particle, same split seeds and training windows, P scaler). One deliberate difference: torch is
re-seeded at every epoch (seed*1000 + epoch) so a run resumed in a new process is reproducible.
usage: python3 cm_ph22_train.py budget_s model:seed ...    e.g. canon_wp1:1 w0:1"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cm_run as R
import cm_split as S

R3 = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")
CFG = {"canon_wp1": dict(wpm=1.0), "w0": dict(wpm=1.0, zero=True)}


def r3_split(seed):
    sp = S.get_split(seed, "P")
    cols = S.global_data()[3]
    idx = [cols.index(c) for c in R3]
    return sp, idx


def imu_split(seed):
    """batch 23 Part B: the 24 IMU channels (columns 14..37 of input S), standardised with the S training scaler."""
    sp = S.get_split(seed, "S")
    assert sp["nv"] == 38
    return sp, list(range(14, 38))


def train(model, seed, deadline, inp="R3"):
    out = f"{R.ROOT}/{inp}_all/{model}_s{seed}"
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"):
        return "done"
    sp, idx = r3_split(seed) if inp == "R3" else imu_split(seed)
    Z = sp["Z"][:, :, idx]
    trw, vaw = Z[sp["tr"]], Z[sp["va"]]
    trw_s = trw[np.random.RandomState(seed).permutation(len(trw))]
    cfg, lr = CFG[model], 0.3
    trd, vad = R.dset(trw_s), R.dset(vaw)
    P, H = f"{out}/m.pt", f"{out}/h.json"
    if os.path.exists(H):
        h = json.load(open(H)); m = torch.load(P, weights_only=False)
    else:
        torch.manual_seed(seed)
        m = R.V(n_visible=len(idx), n_hidden=R.NH, learning_rate=lr)
        if cfg.get("zero"):
            with torch.no_grad():
                m.W_prime.zero_()
        for g in m.optimizer.param_groups:
            if any(p is m.W_prime for p in g["params"]):
                g["lr"] = lr * cfg["wpm"]
        h = {"epoch": 0, "train": [], "val": [], "sig": []}
    for ep in range(h["epoch"], R.TOTAL):
        if time.time() > deadline:
            return "partial"
        torch.manual_seed(seed * 1000 + ep)
        m.sigma.requires_grad_(ep >= R.WARM)
        if cfg.get("zero"):
            m.W_prime.requires_grad_(False)
        try:
            m.fit(trd, batch_size=R.BS, epochs=1)
        except RuntimeError as ex:
            json.dump({"model": model, "seed": seed, "diverged": True, "epoch": ep, "error": str(ex)[:120]},
                      open(f"{out}/done.json", "w"))
            return "diverged"
        with torch.no_grad():
            vm, _ = m.reconstruct(vad)
        h["epoch"] = ep + 1
        h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.mean()))
        torch.save(m, P + ".tmp"); os.replace(P + ".tmp", P)
        json.dump(h, open(H + ".tmp", "w")); os.replace(H + ".tmp", H)
    json.dump({"model": model, "seed": seed, "inp": inp, "channels": list(R3) if inp == "R3" else "S[:, 14:38] (IMU)", "lr": lr, "n_train": len(trw),
               "train_mse_final": h["train"][-1], "val_mse_final": h["val"][-1], "sigma_mean": h["sig"][-1],
               "wprime_absmax": float(m.W_prime.abs().max())}, open(f"{out}/done.json", "w"), indent=1)
    return "done"


if __name__ == "__main__":
    os.environ["TQDM_DISABLE"] = "1"
    torch.set_num_threads(2)
    dl = time.time() + float(sys.argv[1])
    for job in sys.argv[2:]:
        parts = job.split(":")
        mdl, sd = parts[0], parts[1]
        st = train(mdl, int(sd), dl, parts[2] if len(parts) > 2 else "R3")
        print(job, st, flush=True)
        if st == "partial":
            break
