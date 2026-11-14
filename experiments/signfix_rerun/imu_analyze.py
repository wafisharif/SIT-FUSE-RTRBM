"""IMU exploration analysis: reconstruction + speed-class probes (3 walking speeds, unseen test subjects) + magnitude/direction R2 probes on the embeddings. Writes explore/imu_summary.txt"""
import json, glob, os, numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"); D = "experiments/signfix_rerun/imu"
MODELS = ["canon", "w0", "canon_wp1", "pca_frame", "pca_win", "mlp_ae", "gru_ae"]; SEEDS = [int(x) for x in os.environ.get('SEEDS', '1,2,3,4,5,6,7,8,9,10').split(',')]; TAG = os.environ.get('TAG', ''); out = []; P = out.append
rows = {m: [] for m in MODELS}
for m in MODELS:
    for s in SEEDS:
        f = f"{D}/{m}_s{s}/result.json"
        if not os.path.exists(f): continue
        r = json.load(open(f)); L = np.load(f"{D}/labels_s{s}.npz"); etr = np.load(f"{D}/{m}_s{s}/etr.npy"); ete = np.load(f"{D}/{m}_s{s}/ete.npy")
        mu, sd = etr.mean(0), etr.std(0) + 1e-8; Z = lambda e: (e - mu) / sd; ytr, yte = (L["tr_speed"] * 4).round().astype(int), (L["te_speed"] * 4).round().astype(int)
        lr = LogisticRegression(max_iter=3000, C=1.0).fit(Z(etr), ytr); p = lr.predict(Z(ete))
        # label-efficient: 2 labelled sessions per speed class (random, from different subjects)
        rng = np.random.default_rng(s); accs = []
        for rep in range(5):
            idx = []
            for c in np.unique(ytr):
                subj = rng.choice(np.unique(L["tr_subj"][ytr == c]), 3, replace=False); idx += list(np.where(np.isin(L["tr_subj"], subj) & (ytr == c))[0])
            accs.append(LogisticRegression(max_iter=3000).fit(Z(etr[idx]), ytr[idx]).score(Z(ete), yte))
        rf = RandomForestClassifier(40, random_state=0, n_jobs=2).fit(Z(etr[::4]), ytr[::4])
        rows[m].append(dict(seed=s, r2=r["r2_median"], mse=r["test_mse"], acc=float((p == yte).mean()), f1=float(f1_score(yte, p, average="macro")), acc3subj=float(np.mean(accs)), rf=float(rf.score(Z(ete), yte))))
P(f"IMU real-data exploration (subject-level split, unseen test subjects; seeds {SEEDS}, mean over seeds). Chance accuracy = 0.333 (3 speeds).")
P(f"{'model':12}{'n':>3}{'recon R2':>10}{'speed acc(lin)':>16}{'macroF1':>9}{'acc, 3 subj/class':>19}{'speed acc(RF)':>15}")
for m in MODELS:
    if rows[m]: g = lambda k: np.mean([x[k] for x in rows[m]]); P(f"{m:12}{len(rows[m]):>3}{g('r2'):>10.3f}{g('acc'):>16.3f}{g('f1'):>9.3f}{g('acc3subj'):>19.3f}{g('rf'):>15.3f}")
from scipy import stats
rb = np.random.default_rng(0)
REF = os.environ.get("REF", "canon"); MODELS = [REF] + [m for m in MODELS if m != REF]
for k, nm in (("acc", "speed acc (linear)"), ("acc3subj", "speed acc, 3 subj/class"), ("rf", "speed acc (RF)")):
    P(f"\nPaired by seed, {REF} minus X on {nm}; bootstrap 95% CI; Holm over {len(MODELS) - 1}")
    ref = {x["seed"]: x[k] for x in rows[REF]}; res = []
    for m in MODELS[1:]:
        c = [s_ for s_ in ref if s_ in {x["seed"] for x in rows[m]}]; d = np.array([ref[s_] - {x["seed"]: x[k] for x in rows[m]}[s_] for s_ in c])
        bs = [rb.choice(d, len(d)).mean() for _ in range(5000)]; res.append((m, len(d), d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), stats.ttest_1samp(d, 0).pvalue if d.std() > 0 else 1.0))
    o = np.argsort([r[5] for r in res]); adj = {}; run = 0
    for rk, i in enumerate(o): run = max(run, min(1, (len(res) - rk) * res[i][5])); adj[i] = run
    for i, (m, n, mn, lo, hi, pv) in enumerate(res): P(f"   {REF} - {m:10s} n={n} d={mn:+.3f} CI[{lo:+.3f},{hi:+.3f}] holm_p={adj[i]:.3g}")
open(f"experiments/signfix_rerun/explore/imu_summary{TAG}{'' if REF == 'canon' else '_' + REF}.txt", "w").write("\n".join(out)); print("\n".join(out))
