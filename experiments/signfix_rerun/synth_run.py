"""E1 synthetic positive control: one (model, seed, noise) run. Resumable. env: MODEL, SEED, NOISE, TIME_BUDGET_S, [LR_OVERRIDE, OUTSUF].
Mirrors seed_run.py (same classes, schedule: 30 epochs, sigma frozen for first 15, batch 32, grad-clip 1.0, sampled negative particle)."""
import os, sys, json, time
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, f"{REPO}/experiments/signfix_rerun")
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V
from sit_fuse_rtrbm.temporal.rt_gated_variance_gaussian_rbm import RTGatedVarianceGaussianRBM as GV
from sit_fuse_rtrbm.temporal.rt_crbm_variance_gaussian_rbm import RTCRBMVarianceGaussianRBM as CV
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
from synth_data import make_dataset, NV
import round2_common as R2

CFG = {"canon": dict(cls=V, lr=1.0, wpm=0.01), "w0": dict(cls=V, lr=1.0, wpm=1.0, zero=True), "canon_wp1": dict(cls=V, lr=1.0, wpm=1.0), "gated": dict(cls=GV, lr=1.0, wpm=1.0),
       "gnomem": dict(cls=GV, lr=1.0, wpm=1.0, nomem=True), "crbm": dict(cls=CV, lr=0.3, wpm=1.0)}
MODEL = os.environ["MODEL"]; SEED = int(os.environ["SEED"]); NOISE = float(os.environ["NOISE"]); BUDGET = int(os.environ.get("TIME_BUDGET_S", "100"))
cfg = dict(CFG[MODEL]); cfg["lr"] = float(os.environ.get("LR_OVERRIDE", cfg["lr"]))
T = 20; NH = 64; WARM = 15; TOTAL = 30; BS = 32
V.negative_particle = "sample"; V.grad_clip_norm = 1.0
if cfg.get("nomem"): GV.memory = False
OUT = f"experiments/signfix_rerun/synth/{MODEL}_n{NOISE}_s{SEED}{os.environ.get('OUTSUF', '')}"; os.makedirs(OUT, exist_ok=True)
RES = f"{OUT}/result.json"
if os.path.exists(RES): print("ALREADY_DONE", MODEL, SEED); sys.exit(0)

eps, dirs, theta = make_dataset(SEED, NOISE)
np.random.seed(SEED); idx = np.random.permutation(len(eps)); ntr = int(.7 * len(eps)); nv = int(.85 * len(eps))
sets = {"tr": idx[:ntr], "va": idx[ntr:nv], "te": idx[nv:]}
sc = StandardScaler(); [sc.partial_fit(eps[i]) for i in sets["tr"]]


def win(d):
    n = d.shape[0] - T + 1
    return np.stack([d[i:i + T] for i in range(n)]).astype(np.float32)


def build(ids, shuf):
    ws = [win(sc.transform(eps[i])) for i in ids]
    lab = np.concatenate([np.full(len(w), dirs[i]) for w, i in zip(ws, ids)])
    th_last = np.concatenate([theta[i][T - 1:] for i in ids])  # theta at last frame of each window
    s = np.concatenate(ws)
    if shuf:
        p = np.random.permutation(len(s)); s = s[p]; lab = lab[p]; th_last = th_last[p]
    d = SFTemporalDataset(); d.data_full, d.targets_full, d.seq_len, d.transform = np.ascontiguousarray(s), np.zeros(len(s)), T, None
    return d, s, lab, th_last


trd, trw, _, _ = build(sets["tr"], True); vad, _, _, _ = build(sets["va"], False)
_, trw_o, trlab, trth = build(sets["tr"], False); ted, tew, telab, teth = build(sets["te"], False)
P = f"{OUT}/m.pt"; H = f"{OUT}/h.json"; st = time.time()
if os.path.exists(H):
    h = json.load(open(H)); m = torch.load(P, weights_only=False)
else:
    torch.manual_seed(SEED); m = cfg["cls"](n_visible=NV, n_hidden=NH, learning_rate=cfg["lr"])
    if cfg.get("zero"):
        with torch.no_grad(): m.W_prime.zero_()
    for g in m.optimizer.param_groups:
        if any(p is m.W_prime for p in g["params"]): g["lr"] = cfg["lr"] * cfg["wpm"]
    h = {"epoch": 0, "train": [], "val": [], "sig": []}
for ep in range(h["epoch"], TOTAL):
    if hasattr(m, "sigma"): m.sigma.requires_grad_(ep >= WARM)
    if cfg.get("zero"): m.W_prime.requires_grad_(False)
    try:
        m.fit(trd, batch_size=BS, epochs=1)
    except RuntimeError as ex:
        json.dump({"model": MODEL, "seed": SEED, "noise": NOISE, "diverged": True, "epoch": ep, "error": str(ex)[:120]}, open(RES, "w"))
        print(f"[{MODEL} s{SEED}] DIVERGED at epoch {ep}", flush=True); sys.exit(0)
    with torch.no_grad(): vm, _ = m.reconstruct(vad)
    h["epoch"] = ep + 1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.mean()))
    torch.save(m, P + ".tmp"); os.replace(P + ".tmp", P); json.dump(h, open(H + ".tmp", "w")); os.replace(H + ".tmp", H)
    if time.time() - st > BUDGET and ep + 1 < TOTAL: print(f"[{MODEL} s{SEED}] ckpt {ep + 1}/{TOTAL}", flush=True); sys.exit(0)


def embed(w):
    out = []
    with torch.no_grad():
        for s in range(0, len(w), 1024): out.append(m.forward(torch.as_tensor(w[s:s + 1024])).mean(1))
    return torch.cat(out).numpy()


etr, ete = embed(trw_o), embed(tew); mu, sd = etr.mean(0), etr.std(0) + 1e-8
Z = lambda e: (e - mu) / sd
r = {"model": MODEL, "seed": SEED, "noise": NOISE, "cfg": {k: (v if not isinstance(v, type) else v.__name__) for k, v in cfg.items()}}
r["train_mse_final"] = h["train"][-1]; r["val_mse_final"] = h["val"][-1]; r["sigma_mean"] = h["sig"][-1]
with torch.no_grad(): tm, rec = m.reconstruct(ted)
r["test_mse"] = float(tm)
clf = LogisticRegression(C=1.0, max_iter=2000).fit(Z(etr), trlab > 0)
r["probe_direction_acc"] = float(clf.score(Z(ete), telab > 0))
r["probe_direction_train_acc"] = float(clf.score(Z(etr), trlab > 0))
for nm, f in (("cos", np.cos), ("sin", np.sin)):
    r[f"probe_{nm}_last_r2"] = float(Ridge(alpha=1.0).fit(Z(etr), f(trth)).score(Z(ete), f(teth)))
kind = "crbm" if MODEL == "crbm" else ("rnn" if MODEL in ("canon", "w0", "canon_wp1") else None)
if kind:
    r.update(R2.pred_metrics(tew, R2.pred_prior(m, kind, torch.as_tensor(tew)).numpy()))
for k, p in R2.reference_predictors(trw_o, tew).items():
    r[f"ref_{k}_skill"] = R2.pred_metrics(tew, p)["pred_skill"]
json.dump(r, open(RES + ".tmp", "w"), indent=1); os.replace(RES + ".tmp", RES)
if not os.environ.get("KEEP"):
    try: os.remove(P)
    except OSError: pass
print(f"[{MODEL} s{SEED} n{NOISE}] DONE test_mse={r['test_mse']:.1f} dir_acc={r['probe_direction_acc']:.3f} pred_skill={r.get('pred_skill')}", flush=True)
