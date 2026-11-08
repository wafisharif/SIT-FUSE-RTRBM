import sys, time
import numpy as np
sys.path.insert(0, ".")
import cm_rep as P
seed, inp = int(sys.argv[1]), sys.argv[2]
F = P.Frozen(inp, "lt", seed)
rng = np.random.RandomState(0)
idx = np.sort(rng.choice(len(F.Z), 1500, replace=False))
W = F.Z[idx]
chk = {"canon:fe": ("canon", "fe"), "canon:pe": ("canon", "pe"), "canon:re": ("canon", "re"), "pca_win": ("pca_win", "err"), "mlp_ae": ("mlp_ae", "err"), "gru_ae": ("gru_ae", "err"),
       "ctrl:ar5": ("ctrl", "ar5"), "ctrl:mahal_frame": ("ctrl", "mahal_frame"), "ctrl:mahal_diff": ("ctrl", "mahal_diff")}
for k, (m, f) in chk.items():
    ref = np.load(F._path(m, f + ".npy"))[idx]
    new = F.score(k, W)
    rel = np.abs(new - ref).max() / (np.abs(ref).max() + 1e-9)
    print(f"{k:18s} rel max diff {rel:.2e}  OK={rel < 1e-3}")
