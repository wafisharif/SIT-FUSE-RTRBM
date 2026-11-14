"""R5: temporal-order (frame-shuffle) diagnostic on the frozen gait models (PREREGISTRATION_17).
For one (cohort, seed): rebuild the standardised non-overlapping T=30 windows exactly as experiments/signfix_rerun/imu_run.py does, permute the frames of every test window
(independent random permutation per window, fixed seed, the same permutations for every model), recompute the embeddings with the frozen models and score the probes.
Conditions: (a) probe fit on the original training embeddings, applied to shuffled test embeddings; (b) probe refit on shuffled training windows, applied to shuffled test windows.
Gates: the unshuffled embeddings recomputed here equal the stored etr/ete (max abs diff reported); for models with time-mean pooling over a W'=0 / frame-wise map the shuffled test
embeddings must equal the unshuffled ones. Output: experiments/tmlr_review/shuffle/{c1|c2}_s{seed}.json
usage: rv_shuffle_gait.py COHORT SEED   (cohort c1: seeds 11-20, c2: seeds 1-10)"""
import os, sys, json, time
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, f"{REPO}/experiments"); sys.path.insert(0, f"{REPO}/experiments/signfix_rerun")
from imu_data_utils import split_imu_subjects
import baselines_lib as BL

cohort, SEED = sys.argv[1], int(sys.argv[2]); T = 30
DATASET = {"c1": "imu_full", "c2": "bailey2021_npy"}[cohort]; DDIR = f"data/{DATASET}"; OLD = {"c1": "experiments/signfix_rerun/imu", "c2": "experiments/signfix_rerun/imu_bai"}[cohort]
OUTD = os.environ.get("OUTD", "experiments/tmlr_review/shuffle"); os.makedirs(OUTD, exist_ok=True); OUT = f"{OUTD}/{cohort}_s{SEED}.json"
if os.path.exists(OUT): print("ALREADY_DONE", cohort, SEED); sys.exit(0)
meta = json.load(open(f"{DDIR}/metadata.json"))["sessions"]; NV = int(meta[next(iter(meta))]["n_channels"])
sp = split_imu_subjects(DDIR, seed=SEED); sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in sp["train_files"]]


def build(files):
    ws = []
    for f in files:
        d = sc.transform(np.load(f).astype(np.float32)); n = d.shape[0] // T; ws.append(d[: n * T].reshape(n, T, NV))
    return np.concatenate(ws).astype(np.float32)


trw, tew = build(sp["train_files"]), build(sp["test_files"])
L = np.load(f"{OLD}/labels_s{SEED}.npz"); ytr, yte = (L["tr_speed"] * 4).round().astype(int), (L["te_speed"] * 4).round().astype(int)
assert len(trw) == len(ytr) and len(tew) == len(yte)
rng = np.random.default_rng(10_000 + SEED)
perm_te = np.stack([rng.permutation(T) for _ in range(len(tew))]); perm_tr = np.stack([rng.permutation(T) for _ in range(len(trw))])
shuf = lambda w, p: np.take_along_axis(w, p[:, :, None], axis=1)
tew_s, trw_s = shuf(tew, perm_te), shuf(trw, perm_tr)


def embedder(model):
    """returns f(windows)->embedding (numpy) for a frozen stored model, or None if its artefact is missing."""
    d = f"{OLD}/{model}_s{SEED}"
    if model in ("canon_wp1", "canon", "w0"):
        m = torch.load(f"{d}/m.pt", weights_only=False)
        def f(w):
            with torch.no_grad(): return torch.cat([m.forward(torch.as_tensor(w[s:s + 1024])).mean(1) for s in range(0, len(w), 1024)]).numpy()
        return f
    if model in ("mlp_ae", "gru_ae"):
        net = BL.TORCH[model](NV, T); ck = torch.load(f"{d}/ck.pt", weights_only=False); net.load_state_dict(ck["net"]); wrap = BL.TorchWrap(net); return wrap.embed
    if model in ("pca_win", "pca_frame"):  # refit exactly as in imu_run.py (deterministic given the training windows)
        wrap = BL.LINEAR[model](NV, T).fit(trw); return wrap.embed
    if model == "stats":
        return lambda w: np.concatenate([w.mean(1), w.std(1), w.min(1), w.max(1)], axis=1).astype(np.float32)
    raise KeyError(model)


WIN = {}  # per-window correctness, saved for subject-level inference


def probes(etr, ete_list, tag=None):
    mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd
    lin = LogisticRegression(max_iter=3000, C=1.0).fit(Z(etr), ytr); rf = RandomForestClassifier(40, random_state=0, n_jobs=2).fit(Z(etr[::4]), ytr[::4])
    out = []
    for i, e in enumerate(ete_list):
        cl, cr = lin.predict(Z(e)) == yte, rf.predict(Z(e)) == yte
        if tag: WIN[f"{tag}_{i}_lin"], WIN[f"{tag}_{i}_rf"] = cl, cr
        out.append(dict(lin=float(cl.mean()), rf=float(cr.mean())))
    return out


res = {"cohort": cohort, "seed": SEED, "models": {}}
t0 = time.time()
for model in ("canon_wp1", "canon", "w0", "gru_ae", "pca_win", "mlp_ae", "pca_frame", "stats"):
    f = embedder(model); etr0, ete0 = f(trw), f(tew); ete_s, etr_s = f(tew_s), f(trw_s)
    stored = "statfeat" if model == "stats" else model
    st_tr, st_te = np.load(f"{OLD}/{stored}_s{SEED}/etr.npy"), np.load(f"{OLD}/{stored}_s{SEED}/ete.npy")
    gate = float(max(np.abs(etr0 - st_tr).max(), np.abs(ete0 - st_te).max()))
    a_orig, a_shuf = probes(etr0, [ete0, ete_s], tag=f"{model}_A")  # (a) probe on original train embeddings
    b_orig, b_shuf = probes(etr_s, [ete_s], tag=f"{model}_B")[0], None  # (b) probe on shuffled train embeddings, shuffled test
    rel = float(np.linalg.norm(ete_s - ete0) / np.linalg.norm(ete0))
    res["models"][model] = dict(gate_max_abs_diff_vs_stored=gate, rel_embedding_change=rel, max_abs_embedding_change=float(np.abs(ete_s - ete0).max()), orig=a_orig, shuf_a=a_shuf, shuf_b=b_orig)
    print(cohort, SEED, model, f"gate {gate:.1e} relchange {rel:.2e} orig {a_orig} shufA {a_shuf} shufB {b_orig}", flush=True)
res["seconds"] = time.time() - t0
np.savez_compressed(OUT.replace(".json", "_win.npz"), te_subj=L["te_subj"], **WIN)
json.dump(res, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
