"""AUDIT T4: does the RTDBN stacking glue (RTDBN._encode_dataset -> layer 2 -> RTDBN.encode) preserve information that layer 1 already holds?
Layer 1 = the CD-1 model from t3 (nh=64, lr 0.3, W' lr x1) which passes the order-sensitive positive control (direction acc 1.0).
Layer 2 = trained through RTDBN's own _encode_dataset on layer-1 hidden sequences, same schedule (30 epochs, sigma frozen 15, lr 0.3), resumable.
Usage: python t4_rtdbn_stack.py <layer2 type: variance_gaussian|bernoulli> .  Evaluates: direction probe (time-mean embedding), phase R2 (cos/sin of last theta) for layer1 vs RTDBN.encode (2-layer).
"""
import sys, os, time, json
import numpy as np, torch
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
sys.path.insert(0, REPO + "/src"); sys.path.insert(0, REPO + "/experiments/signfix_rerun")
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from synth_data import make_dataset, NV
from sit_fuse_rtrbm.temporal.rtdbn import RTDBN
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V
from sit_fuse_rtrbm.temporal.rtrbm import RTRBM
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
L2 = sys.argv[1]; T = 20; SEED = 1; NOISE = 0.2; LR2 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
eps, dirs, theta = make_dataset(SEED, NOISE)
np.random.seed(SEED); idx = np.random.permutation(len(eps)); ntr = int(.7 * len(eps)); nva = int(.85 * len(eps))
sets = {"tr": idx[:ntr], "te": idx[nva:]}
sc = StandardScaler(); [sc.partial_fit(eps[i]) for i in sets["tr"]]
win = lambda d: np.stack([d[i:i + T] for i in range(d.shape[0] - T + 1)]).astype(np.float32)
def build(ids):
    ws = [win(sc.transform(eps[i])) for i in ids]
    return np.concatenate(ws), np.concatenate([np.full(len(w), dirs[i]) for w, i in zip(ws, ids)]), np.concatenate([theta[i][T - 1:] for i in ids])
Xtr, ytr, thtr = build(sets["tr"]); Xte, yte, thte = build(sets["te"])
m1, ep = torch.load(f"{REPO}/experiments/audit/ckpt/cd_64_0.3_1.0.pt", weights_only=False); assert ep == 30
net = RTDBN(model=("variance_gaussian", "variance_gaussian"), n_visible=NV, n_hidden=(64, 64), steps=(1, 1), learning_rate=(0.3, LR2), momentum=(0., 0.), decay=(0., 0.), temperature=(1., 1.))
net.models[0] = m1
if L2 == "bernoulli":
    RTRBM.grad_clip_norm = 1.0
    net.models[1] = RTRBM(n_visible=64, n_hidden=64, steps=1, learning_rate=LR2)
d = SFTemporalDataset(); p = np.random.RandomState(0).permutation(len(Xtr)); d.data_full, d.targets_full, d.seq_len, d.transform = np.ascontiguousarray(Xtr[p]), np.zeros(len(Xtr)), T, None
for q in net.models[0].parameters(): q.requires_grad_(False)
enc = net._encode_dataset(d, net.models[0], 32)  # RTDBN's own glue
print("encoded dataset:", tuple(enc.data.shape) if hasattr(enc, "data") else type(enc), flush=True)
CK = f"{REPO}/experiments/audit/ckpt/rtdbn_l2_{L2}_{LR2}.pt"
if os.path.exists(CK): m2, e0 = torch.load(CK, weights_only=False)
else: m2, e0 = net.models[1], 0
st = time.time()
for e in range(e0, 30):
    if hasattr(m2, "sigma"): m2.sigma.requires_grad_(e >= 15)
    m2.fit(enc, batch_size=32, epochs=1); torch.save((m2, e + 1), CK + ".tmp"); os.replace(CK + ".tmp", CK)
    if time.time() - st > 135 and e + 1 < 30: print(f"CKPT {e + 1}/30 rerun", flush=True); sys.exit(3)
net.models[1] = m2


def probe(emb_tr, emb_te, tag):
    mu, sd = emb_tr.mean(0), emb_tr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd
    clf = LogisticRegression(C=1.0, max_iter=3000).fit(Z(emb_tr), ytr > 0)
    r2 = [Ridge(alpha=1.0).fit(Z(emb_tr), f(thtr)).score(Z(emb_te), f(thte)) for f in (np.cos, np.sin)]
    print(f"{tag:34s} dir_test={clf.score(Z(emb_te), yte > 0):.3f} dir_train={clf.score(Z(emb_tr), ytr > 0):.3f}  cos/sin(theta_last) R2={r2[0]:.3f}/{r2[1]:.3f}  dim={emb_tr.shape[1]}")


with torch.no_grad():
    e1 = lambda X: m1.forward(torch.as_tensor(X)).mean(1).numpy()
    e2 = lambda X: net.encode(torch.as_tensor(X)).numpy()
    probe(e1(Xtr), e1(Xte), "layer-1 only (time-mean h1)")
    probe(e2(Xtr), e2(Xte), f"RTDBN 2-layer ({L2}) encode()")
    h1 = m1.forward(torch.as_tensor(Xte)); print("layer-1 hidden: frac saturated:", ((h1 < .02) | (h1 > .98)).float().mean().item(), "| layer-2 sigma:", getattr(m2, "sigma", torch.zeros(1)).mean().item())
