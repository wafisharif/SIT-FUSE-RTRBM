import sys, time
import numpy as np
sys.path.insert(0, ".")
import cm_rep as P
seed, inp = int(sys.argv[1]), sys.argv[2]
t0 = time.time()
F = P.Frozen(inp, "all", seed)
n = 1500
rng = np.random.RandomState(0)
idx = np.sort(rng.choice(len(F.Z), n, replace=False))
W = F.Z[idx]
print("setup", round(time.time() - t0), "s")
for m in P.ALL_MODELS:
    E = np.load(F._path(m, "emb.npy")).astype(np.float32)[idx]
    N = F.embed(m, W)
    tol = 2e-3 * (np.abs(E).max() + 1e-6)  # emb.npy was stored as float16 for dim > 1
    print(f"{m:10s} max|diff| {np.abs(N - E).max():.5f}  (float16 tol {tol:.4f})  OK={np.abs(N - E).max() <= max(tol, 1e-3)}")
