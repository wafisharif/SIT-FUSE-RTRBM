"""REAL IMU study (data/imu_full: 57 subjects x 3 walking speeds, 66 joint-angle channels, 60 Hz). One (MODEL, SEED) run; SEED = subject-split seed. Resumable.
env: MODEL in canon|w0|canon_wp1|pca_frame|pca_win|mlp_ae|gru_ae, SEED, TIME_BUDGET_S, [LR_OVERRIDE, OUTSUF, KEEP].
Protocol (same as the reach study): subject-level 70/15/15 split, StandardScaler fit on train sessions, non-overlapping T=30 windows, 64 hidden/embedding units, 30 epochs
(sigma frozen for the first 15), batch 32, grad-clip 1.0, sampled negative particle. Embedding = time-mean of the hidden activations. Output imu/{MODEL}_s{SEED}{OUTSUF}/"""
import os, sys, json, time
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, f"{REPO}/experiments"); sys.path.insert(0, f"{REPO}/experiments/signfix_rerun")
from imu_data_utils import split_imu_subjects
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
import baselines_lib as BL

MODEL = os.environ["MODEL"]; SEED = int(os.environ["SEED"]); BUDGET = int(os.environ.get("TIME_BUDGET_S", "100")); SUF = os.environ.get("OUTSUF", "")
DATASET = os.environ.get("DATASET", "imu_full"); DDIR = f"data/{DATASET}"; IROOT = "experiments/tmlr_review/runs/" + ("c1" if DATASET == "imu_full" else "c2")
T, NH, TOTAL, WARM, BS = 30, 64, 30, int(os.environ.get("WARM", "15")), 32; NV = int(json.load(open(f"{DDIR}/metadata.json"))["sessions"][next(iter(json.load(open(f"{DDIR}/metadata.json"))["sessions"]))]["n_channels"])
RBM = {"canon": dict(lr=1.0, wpm=0.01), "w0": dict(lr=1.0, wpm=1.0, zero=True), "canon_wp1": dict(lr=1.0, wpm=1.0), "canon_wp01": dict(lr=1.0, wpm=0.1)}
OUT = f"{IROOT}/{MODEL}_s{SEED}{SUF}"; os.makedirs(OUT, exist_ok=True); RES = f"{OUT}/result.json"
if os.path.exists(RES): print("ALREADY_DONE", MODEL, SEED); sys.exit(0)
V.negative_particle = "sample"; V.grad_clip_norm = 1.0

sp = split_imu_subjects(DDIR, seed=SEED)
meta = json.load(open(f"{DDIR}/metadata.json"))["sessions"]
sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in sp["train_files"]]


def build(files, shuf=False):
    ws, sp_, sj, tt = [], [], [], []
    for f in files:
        name = os.path.basename(f)[:-4]; d = sc.transform(np.load(f).astype(np.float32)); n = d.shape[0] // T
        w = d[: n * T].reshape(n, T, NV); ws.append(w); sp_.append(np.full(n, float(meta[name]["speed"]))); sj.append(np.full(n, int(meta[name]["subject"][1:]))); tt.append(np.linspace(0, 1, n))
    w, s, j, t = map(np.concatenate, (ws, sp_, sj, tt)); w = w.astype(np.float32)
    if shuf:
        p = np.random.RandomState(SEED).permutation(len(w)); w, s, j, t = w[p], s[p], j[p], t[p]
    return w, s, j, t


trw_s, _, _, _ = build(sp["train_files"], True)
if os.environ.get("FRAME_SHUF_TRAIN") == "1":  # PREREGISTRATION_18: permute the frames of every TRAINING window (fixed, independent per window); val/embedding/probe windows stay ordered
    _rs = np.random.RandomState(30000 + SEED); _pf = np.stack([_rs.permutation(T) for _ in range(len(trw_s))])
    _orig = trw_s; trw_s = np.ascontiguousarray(np.take_along_axis(trw_s, _pf[:, :, None], axis=1))
    assert np.array_equal(np.sort(trw_s, axis=1), np.sort(_orig, axis=1)) and np.mean((_pf != np.arange(T)).any(1)) > 0.99
    print(f"[FRAME_SHUF_TRAIN] {len(trw_s)} training windows frame-permuted; reordered share {np.mean((_pf != np.arange(T)).any(1)):.4f}", flush=True); del _orig
trw, trs, trj, trt = build(sp["train_files"]); vaw, vas, _, _ = build(sp["val_files"]); tew, tes, tej, tet = build(sp["test_files"])
np.savez(f"{IROOT}/labels_s{SEED}.npz", tr_speed=trs, tr_subj=trj, tr_t=trt, te_speed=tes, te_subj=tej, te_t=tet) if not os.path.exists(f"{IROOT}/labels_s{SEED}.npz") else None


def dset(w):
    d = SFTemporalDataset(); d.data_full, d.targets_full, d.seq_len, d.transform = np.ascontiguousarray(w), np.zeros(len(w)), T, None; return d


r = {"model": MODEL, "seed": SEED, "n_train": len(trw), "n_val": len(vaw), "n_test": len(tew), "warm": WARM}
st = time.time()
if MODEL in RBM:
    cfg = dict(RBM[MODEL]); cfg["lr"] = float(os.environ.get("LR_OVERRIDE", cfg["lr"])); r["lr"] = cfg["lr"]; r["wpm"] = cfg["wpm"]
    trd, vad, ted = dset(trw_s), dset(vaw), dset(tew); P = f"{OUT}/m.pt"; H = f"{OUT}/h.json"
    if os.path.exists(H): h = json.load(open(H)); m = torch.load(P, weights_only=False)
    else:
        torch.manual_seed(SEED); m = V(n_visible=NV, n_hidden=NH, learning_rate=cfg["lr"])
        if cfg.get("zero"):
            with torch.no_grad(): m.W_prime.zero_()
        for g in m.optimizer.param_groups:
            if any(p is m.W_prime for p in g["params"]): g["lr"] = cfg["lr"] * cfg["wpm"]
        h = {"epoch": 0, "train": [], "val": [], "sig": []}
    for ep in range(h["epoch"], TOTAL):
        if os.environ.get("EPOCH_SEED") == "1": torch.manual_seed(SEED * 1000 + ep)  # gate runs only (PREREGISTRATION_20 amendment): makes each epoch's random draws independent of where a run was resumed; off by default
        m.sigma.requires_grad_(ep >= WARM)
        if cfg.get("zero"): m.W_prime.requires_grad_(False)
        try: m.fit(trd, batch_size=BS, epochs=1)
        except RuntimeError as ex:
            json.dump({**r, "diverged": True, "epoch": ep, "error": str(ex)[:120]}, open(RES, "w")); print(f"[{MODEL} s{SEED}] DIVERGED at {ep}", flush=True); sys.exit(0)
        with torch.no_grad(): vm, _ = m.reconstruct(vad)
        h["epoch"] = ep + 1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.mean()))
        torch.save(m, P + ".tmp"); os.replace(P + ".tmp", P); json.dump(h, open(H + ".tmp", "w")); os.replace(H + ".tmp", H)
        if time.time() - st > BUDGET and ep + 1 < TOTAL: print(f"[{MODEL} s{SEED}] ckpt {ep + 1}/{TOTAL} val={h['val'][-1]:.1f}", flush=True); sys.exit(0)
    r["train_mse_final"], r["val_mse_final"], r["sigma_mean"] = h["train"][-1], h["val"][-1], h["sig"][-1]
    def embed(w):
        with torch.no_grad(): return torch.cat([m.forward(torch.as_tensor(w[s:s + 1024])).mean(1) for s in range(0, len(w), 1024)]).numpy()
    with torch.no_grad(): tm, rec = m.reconstruct(ted)
    r["test_mse"] = float(tm); rec = rec.numpy()
else:
    LRS = json.load(open("experiments/signfix_rerun/baseline_lrs.json")); LR = float(os.environ.get("LR", LRS.get(f"real:{MODEL}", 1e-3))); r["lr"] = None if MODEL in BL.LINEAR else LR
    if MODEL in BL.LINEAR: wrap = BL.LINEAR[MODEL](NV, T).fit(trw)
    else:
        P = f"{OUT}/ck.pt"; torch.manual_seed(SEED); net = BL.TORCH[MODEL](NV, T); opt = torch.optim.Adam(net.parameters(), lr=LR); h = {"epoch": 0, "train": [], "val": []}
        if os.path.exists(P): ck = torch.load(P, weights_only=False); net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); h = ck["h"]
        X = torch.as_tensor(trw_s)
        for ep in range(h["epoch"], TOTAL):
            net.train(); perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(SEED * 1000 + ep)); tot = 0.0; nb = 0
            for s in range(0, len(X), BS):
                xb = X[perm[s:s + BS]]; rc, _ = net(xb); loss = ((rc - xb) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); nb += 1
            wrap = BL.TorchWrap(net); h["epoch"] = ep + 1; h["train"].append(tot / nb); h["val"].append(BL.window_sse(vaw, wrap.recon(vaw)))
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "h": h}, P + ".tmp"); os.replace(P + ".tmp", P)
            if time.time() - st > BUDGET and ep + 1 < TOTAL: print(f"[{MODEL} s{SEED}] ckpt {ep + 1}/{TOTAL} val={h['val'][-1]:.1f}", flush=True); sys.exit(0)
        wrap = BL.TorchWrap(net)
    r["val_mse_final"] = BL.window_sse(vaw, wrap.recon(vaw)); rec = wrap.recon(tew); r["test_mse"] = BL.window_sse(tew, rec); embed = wrap.embed
var = tew.reshape(-1, NV).var(0); err = ((tew - rec) ** 2).reshape(-1, NV).mean(0); r2 = 1 - err / var
r["r2_median"] = float(np.median(r2)); r["r2_neg"] = int((r2 < 0).sum())
np.save(f"{OUT}/etr.npy", embed(trw).astype(np.float32)); np.save(f"{OUT}/ete.npy", embed(tew).astype(np.float32))
json.dump(r, open(RES + ".tmp", "w"), indent=1); os.replace(RES + ".tmp", RES)
print(f"[{MODEL} s{SEED}] DONE val={r['val_mse_final']:.1f} test={r['test_mse']:.1f} r2med={r['r2_median']:.3f}", flush=True)
