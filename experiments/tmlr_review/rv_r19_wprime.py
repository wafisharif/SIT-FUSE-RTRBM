"""PREREGISTRATION_19 B: W' diagnostics. For each stored model: ||W'||_F, ||W'||_2 (spectral), ||W||_F, and on the test windows the ratio
||W' h_{t-1}|| / ||W^T (v_t / sigma^2)|| (recurrent vs data input to the hidden units, bias b and h_0 excluded), per window and step t >= 2.
Gate: hidden probabilities rebuilt from the two terms + b equal m.forward() to 1e-5; W'=0 models have W' exactly 0. Writes out/r19_wprime.txt/json."""
import os, sys, json, glob
import numpy as np, torch, torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, f"{REPO}/experiments"); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from imu_data_utils import split_imu_subjects
import rv_reach_cache as RC
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM  # noqa: F401 (needed for torch.load)
OUT = "experiments/tmlr_review/out"; lines = []; res = {}
def P(x=""): lines.append(x); print(x)
def diag(m, w):
    x = torch.as_tensor(w); B, T, V = x.shape; h = m.h0.unsqueeze(0).expand(B, -1); sig2 = torch.pow(m.sigma, 2) + 1e-10  # learnergy constants.EPSILON, as in hidden_sampling()
    ratios, probs_all = [], []
    with torch.no_grad():
        ref = m.forward(x)
        for t in range(T):
            data = F.linear(torch.div(x[:, t, :], sig2), m.W.t()); rec = F.linear(h, m.W_prime)
            p = torch.clamp(torch.sigmoid(data + F.linear(h, m.W_prime, m.b)), 1e-6, 1 - 1e-6); probs_all.append(p)  # same operation order as hidden_sampling()
            if t >= 1: ratios.append((rec.norm(dim=1) / data.norm(dim=1)).numpy())
            h = p
        gate = float((torch.stack(probs_all, 1) - ref).abs().max())
    return np.concatenate(ratios), gate
def mats(m):
    with torch.no_grad():
        Wp = m.W_prime.detach(); return float(Wp.norm()), float(torch.linalg.matrix_norm(Wp, ord=2)), float(m.W.detach().norm())
def gait_test_windows(cohort, seed):
    D = {"c1": "data/imu_full", "c2": "data/bailey2021_npy"}[cohort]; meta = json.load(open(f"{D}/metadata.json"))["sessions"]; NV = int(meta[next(iter(meta))]["n_channels"]); T = 30
    sp = split_imu_subjects(D, seed=seed); sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in sp["train_files"]]
    ws = []
    for f in sp["test_files"]:
        d = sc.transform(np.load(f).astype(np.float32)); n = d.shape[0] // T; ws.append(d[: n * T].reshape(n, T, NV))
    return np.concatenate(ws).astype(np.float32)
SETS = {
 "reach": (list(range(1, 11)), {"W'=0": "experiments/signfix_rerun/seeds/w0_s{s}", "x0.01 (canonical)": "experiments/signfix_rerun/seeds/canon_s{s}",
            "x0.1": "experiments/tmlr_review/runs/reach/canon_wp01_s{s}", "x1": "experiments/signfix_rerun/seeds/canon_wp1_s{s}"}),
 "c1": (list(range(11, 21)), {"W'=0": "experiments/signfix_rerun/imu/w0_s{s}", "x0.01 (canonical)": "experiments/signfix_rerun/imu/canon_s{s}", "x1": "experiments/signfix_rerun/imu/canon_wp1_s{s}"}),
 "c2": (list(range(1, 11)), {"W'=0": "experiments/signfix_rerun/imu_bai/w0_s{s}", "x0.01 (canonical)": "experiments/signfix_rerun/imu_bai/canon_s{s}",
            "x0.1": "experiments/tmlr_review/runs/c2/canon_wp01_s{s}", "x1": "experiments/signfix_rerun/imu_bai/canon_wp1_s{s}"})}
maxgate = 0.0
for ds, (seeds, models) in SETS.items():
    P("=" * 100); P({"reach": "Reach (test windows, T=20)", "c1": "Gait cohort 1 (splits 11-20, T=30)", "c2": "Gait cohort 2 (splits 1-10, T=30)"}[ds]); res[ds] = {}
    rows = {k: {"fro": [], "spec": [], "wfro": [], "med": [], "q1": [], "q3": [], "mean": []} for k in models}
    for s in seeds:
        w = RC.split(s)["tew"] if ds == "reach" else gait_test_windows(ds, s)
        for k, pth in models.items():
            m = torch.load(pth.format(s=s) + "/m.pt", weights_only=False); fro, spec, wfro = mats(m)
            r, gate = diag(m, w); maxgate = max(maxgate, gate)
            if k == "W'=0": assert fro == 0.0, (ds, s, fro)
            d = rows[k]; d["fro"].append(fro); d["spec"].append(spec); d["wfro"].append(wfro); d["med"].append(float(np.median(r))); d["q1"].append(float(np.percentile(r, 25))); d["q3"].append(float(np.percentile(r, 75))); d["mean"].append(float(r.mean()))
    for k, d in rows.items():
        P(f"  {k:18s} ||W'||_F {np.mean(d['fro']):7.3f} (SD {np.std(d['fro'], ddof=1):.3f})  ||W'||_2 {np.mean(d['spec']):6.3f}  ||W||_F {np.mean(d['wfro']):7.3f} | recurrent/data input ratio: median {np.mean(d['med']):.4f} [IQR {np.mean(d['q1']):.4f}-{np.mean(d['q3']):.4f}], mean {np.mean(d['mean']):.4f}")
        res[ds][k] = {kk: [float(np.mean(v)), float(np.std(v, ddof=1))] for kk, v in d.items()}
P(f"\n[Gate] max |rebuilt hidden probabilities - m.forward()| = {maxgate:.2e} (must be < 1e-5); W'=0 models have ||W'|| = 0 exactly (asserted)")
assert maxgate < 1e-5
json.dump(res, open(f"{OUT}/r19_wprime.json", "w"), indent=1); open(f"{OUT}/r19_wprime.txt", "w").write("\n".join(lines))
