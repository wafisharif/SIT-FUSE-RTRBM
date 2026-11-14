"""G0: fraction of per-timestep hidden activations saturated (<0.02 or >0.98) per model/lr/seed on a fixed common set of windows (first 12 sessions, non-overlapping T=30, global standardisation)."""
import sys, os, glob, json, numpy as np, torch
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"); sys.path.insert(0, "src"); sys.path.insert(0, ".")
import torch.nn.functional as F
fs = sorted(glob.glob("data/bailey2021_npy/BAI_*.npy"))[:12]; X = [np.load(f) for f in fs]; allx = np.concatenate(X); mu, sd = allx.mean(0), allx.std(0) + 1e-8; T = 30
W = np.concatenate([np.stack([((x - mu) / sd)[i:i + T] for i in range(0, len(x) - T, T)]) for x in X]).astype(np.float32); x = torch.as_tensor(W[:1500])
D = "experiments/signfix_rerun/imu_bai"; res = {}
for lr, suf in (("0.03", "_lr0.03"), ("0.1", "_lr0.1"), ("0.3", "")):
    for m in ("canon_wp1", "w0"):
        v = []
        for s in range(1, 11):
            p = f"{D}/{m}_s{s}{suf}/m.pt"
            if not os.path.exists(p): continue
            mod = torch.load(p, weights_only=False)
            with torch.no_grad():
                hp = mod.h0.unsqueeze(0).expand(len(x), -1); hs = []; vd = []; rd = []
                for t in range(T):
                    s2 = mod.sigma ** 2 + 1e-10; vd.append(F.linear(x[:, t] / s2, mod.W.t())); rd.append(F.linear(hp, mod.W_prime)); hp = mod.hidden_sampling(x[:, t], hp)[0]; hs.append(hp)
                hs = torch.cat(hs); sat = ((hs < .02) | (hs > .98)).float().mean().item(); ratio = (torch.cat(rd).std() / torch.cat(vd).std()).item()
            v.append((sat, ratio, mod.sigma.mean().item()))
        a = np.array(v); res[f"{m}@{lr}"] = a
        if len(a): print(f"{m:10s} lr={lr:5s} n={len(a):2d} saturated={a[:, 0].mean():.3f}±{a[:, 0].std():.3f}  rec/vis drive={a[:, 1].mean():.3f}  sigma={a[:, 2].mean():.3f}")
