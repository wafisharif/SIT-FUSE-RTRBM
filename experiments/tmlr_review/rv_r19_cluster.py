"""PREREGISTRATION_19 C: reach clustering baselines. Per seed (cached in cache/reach_clust/s{seed}.npz/.json):
k-means (k=10, n_init=20, random_state=seed, as seed_run.py) on the train+validation windows for 8 representations; NMI with episode-progress bins
(ten equal-width bins, as seed_run.py) and reach-distance bins (deciles of the window-mean reach-error norm in metres); shuffled-label reference
(100 permutations); labels of one common window set (all 100 episodes) for cross-seed ARI.
usage: rv_r19_cluster.py run [BUDGET_S] | rv_r19_cluster.py report"""
import os, sys, json, glob, time
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as NMI, silhouette_score, adjusted_rand_score as ARI
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, f"{REPO}/experiments/signfix_rerun"); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
import baselines_lib as BL
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM  # noqa: F401
from rv_stats import holm
T = 20; NV = 80; SEEDS = list(range(1, 11)); CD = "experiments/tmlr_review/cache/reach_clust"; os.makedirs(CD, exist_ok=True); OUT = "experiments/tmlr_review/out"
REPS = ["RTRBM (canonical)", "RTRBM W'=0", "PCA window", "PCA frame", "MLP-AE", "GRU-AE", "raw windows", "window means"]
FILES = sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy"))
def win(d): n = d.shape[0] - T + 1; return np.stack([d[i:i + T] for i in range(n)]).astype(np.float32)
def run_seed(seed):
    if os.path.exists(f"{CD}/s{seed}.json"): return "cached"
    np.random.seed(seed); idx = np.random.permutation(len(FILES)); ntr = int(.7 * len(FILES)); nv = int(.85 * len(FILES))
    trf, vaf = [FILES[i] for i in idx[:ntr]], [FILES[i] for i in idx[ntr:nv]]
    sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in trf]
    def build(fs):
        ws, ph, rd = [], [], []
        for f in fs:
            raw = np.load(f).astype(np.float32); w = win(sc.transform(raw)); ws.append(w); ph.append(np.linspace(0, 1, len(w)))
            rn = np.linalg.norm(raw[:, 43:46], axis=1); rd.append(np.array([rn[i:i + T].mean() for i in range(len(w))]))
        return np.concatenate(ws), np.concatenate(ph), np.concatenate(rd)
    trw, _, _ = build(trf); tvw, tvph, tvrd = build(trf + vaf); allw, _, _ = build(FILES)
    def rbm(path):
        m = torch.load(path + "/m.pt", weights_only=False)
        def f(w):
            with torch.no_grad(): return torch.cat([m.forward(torch.as_tensor(w[s:s + 1024])).mean(1) for s in range(0, len(w), 1024)]).numpy()
        return f
    def ae(kind):
        net = BL.TORCH[kind](NV, T); ck = torch.load(f"experiments/signfix_rerun/baselines/real/{kind}_s{seed}/ck.pt", weights_only=False); net.load_state_dict(ck["net"]); return BL.TorchWrap(net).embed
    enc = {"RTRBM (canonical)": rbm(f"experiments/signfix_rerun/seeds/canon_s{seed}"), "RTRBM W'=0": rbm(f"experiments/signfix_rerun/seeds/w0_s{seed}"),
           "PCA window": BL.LINEAR["pca_win"](NV, T).fit(trw).embed, "PCA frame": BL.LINEAR["pca_frame"](NV, T).fit(trw).embed,
           "MLP-AE": ae("mlp_ae"), "GRU-AE": ae("gru_ae"), "raw windows": lambda w: w.reshape(len(w), -1), "window means": lambda w: w.mean(1)}
    phb = np.digitize(tvph, np.linspace(0, 1, 11)[1:-1]); rdb = np.digitize(tvrd, np.quantile(tvrd, np.linspace(0, 1, 11)[1:-1]))
    rng = np.random.default_rng(0); perms = [rng.permutation(len(phb)) for _ in range(100)]
    out = {"seed": seed, "n_tv": int(len(tvw)), "n_all": int(len(allw)), "reps": {}}; common = {}
    for k, f in enc.items():
        X = np.asarray(f(tvw), dtype=np.float32); km = KMeans(10, n_init=20, random_state=seed).fit(X); a = km.labels_
        common[k] = km.predict(np.asarray(f(allw), dtype=np.float32))
        o = {"nmi_progress": float(NMI(phb, a)), "nmi_reach": float(NMI(rdb, a)),
             "shuf_progress": [float(v) for v in np.percentile([NMI(phb[p], a) for p in perms], [50, 99])] + [float(np.mean([NMI(phb[p], a) for p in perms]))],
             "shuf_reach": [float(v) for v in np.percentile([NMI(rdb[p], a) for p in perms], [50, 99])] + [float(np.mean([NMI(rdb[p], a) for p in perms]))],
             "dim": int(X.shape[1])}
        if k == "RTRBM (canonical)":
            st = json.load(open(f"experiments/signfix_rerun/seeds/canon_s{seed}/result.json"))
            o["sil"] = float(silhouette_score(X, a, sample_size=5000, random_state=seed)); o["gate_nmi"] = abs(o["nmi_progress"] - st["nmi_phase"]); o["gate_sil"] = abs(o["sil"] - st["tv_sil"])
        out["reps"][k] = o
    np.savez_compressed(f"{CD}/s{seed}.npz", **{k.replace(" ", "_").replace("'", ""): v for k, v in common.items()})
    json.dump(out, open(f"{CD}/s{seed}.json", "w"), indent=1); return f"done ({out['n_tv']} train+val windows, {out['n_all']} common)"
def report():
    lines = []; P = lambda x="": (lines.append(x), print(x))
    R = {s: json.load(open(f"{CD}/s{s}.json")) for s in SEEDS}; L = {s: np.load(f"{CD}/s{s}.npz") for s in SEEDS}
    g1 = max(R[s]["reps"]["RTRBM (canonical)"]["gate_nmi"] for s in SEEDS); g2 = max(R[s]["reps"]["RTRBM (canonical)"]["gate_sil"] for s in SEEDS)
    P(f"[Gate] canonical RTRBM recomputed vs stored: max |NMI(progress) diff| {g1:.4f}, max |silhouette diff| {g2:.4f} (must be <= 0.005)"); assert g1 <= 0.005 and g2 <= 0.005
    P(f"train+validation windows per seed: {R[1]['n_tv']}; common window set for ARI: {R[1]['n_all']} (all 100 episodes)")
    P("\nRepresentation | dim | NMI episode progress | NMI reach distance | shuffled-label reference (99th pct, progress / reach) | cross-seed ARI (mean, SD over 45 pairs)")
    res = {}
    for k in REPS:
        npz = k.replace(" ", "_").replace("'", ""); ar = [ARI(L[a][npz], L[b][npz]) for i, a in enumerate(SEEDS) for b in SEEDS[i + 1:]]
        pr = np.array([R[s]["reps"][k]["nmi_progress"] for s in SEEDS]); rd = np.array([R[s]["reps"][k]["nmi_reach"] for s in SEEDS])
        sp = max(R[s]["reps"][k]["shuf_progress"][1] for s in SEEDS); sr = max(R[s]["reps"][k]["shuf_reach"][1] for s in SEEDS)
        P(f"  {k:18s} {R[1]['reps'][k]['dim']:5d} | {pr.mean():.3f} ({pr.std(ddof=1):.3f}) | {rd.mean():.3f} ({rd.std(ddof=1):.3f}) | {sp:.4f} / {sr:.4f} | {np.mean(ar):.3f} ({np.std(ar, ddof=1):.3f})")
        res[k] = dict(nmi_progress=[float(pr.mean()), float(pr.std(ddof=1))], nmi_reach=[float(rd.mean()), float(rd.std(ddof=1))], shuf99_progress=sp, shuf99_reach=sr, ari=[float(np.mean(ar)), float(np.std(ar, ddof=1))])
    P("\nCanonical RTRBM minus raw windows / window means, paired over the 10 seeds (bootstrap CI over seeds, 10,000, seed 0)")
    rng = np.random.default_rng(0)
    for tgt in ("nmi_progress", "nmi_reach"):
        for b in ("raw windows", "window means", "RTRBM W'=0"):
            d = np.array([R[s]["reps"]["RTRBM (canonical)"][tgt] - R[s]["reps"][b][tgt] for s in SEEDS]); bs = np.sort([rng.choice(d, len(d)).mean() for _ in range(10000)])
            P(f"  {tgt:13s} canonical - {b:13s} {d.mean():+.3f} CI[{bs[250]:+.3f},{bs[9749]:+.3f}]  canonical higher in {int((d>0).sum())}/10 seeds"); res[f"diff|{tgt}|{b}"] = [float(d.mean()), float(bs[250]), float(bs[9749])]
    json.dump(res, open(f"{OUT}/r19_cluster.json", "w"), indent=1); open(f"{OUT}/r19_cluster.txt", "w").write("\n".join(lines))
if __name__ == "__main__":
    if sys.argv[1] == "report": report()
    else:
        budget = float(sys.argv[2]) if len(sys.argv) > 2 else 150; t0 = time.time()
        for s in SEEDS:
            if time.time() - t0 > budget: print("TIME_BUDGET_REACHED"); break
            r = run_seed(s); print("seed", s, r, int(time.time() - t0), "s", flush=True)
