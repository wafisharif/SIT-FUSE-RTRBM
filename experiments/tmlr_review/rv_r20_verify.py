"""Independent verification of PREREGISTRATION_20 results. Does not import rv_stats, rv_r20_analysis or the cache scripts.
(1) gait: test embeddings recomputed from the saved models (sample of runs) equal ete.npy; (2) gait: both probes refit from etr/ete + labels for all 40 new runs equal the cached
per-window correctness; (3) gait contrasts recomputed (own subject aggregation, exact sign-flip enumeration for cohort 2, other seeds for cohort 1 and the bootstrap, own Holm),
same significance decisions; (4) reach: probe R^2 per split recomputed directly from the cached predictions, contrasts with an independent episode bootstrap (other seed);
(5) reconstruction numbers re-read from result.json. Writes out/r20_verify.txt"""
import os, sys, json, itertools
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, f"{REPO}/experiments")
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM  # noqa: F401
from imu_data_utils import split_imu_subjects
PARTS = sys.argv[1] if len(sys.argv) > 1 else "12345"
R = json.load(open("experiments/tmlr_review/out/r20_variance.json")); out = []; fails = []; n = [0]
def P(x): out.append(x); print(x)
def check(name, mine, rep, tol):
    n[0] += 1; ok = abs(mine - rep) <= tol
    if not ok: fails.append(name); P(f"FAIL {name}: {mine} vs {rep}")
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj
DIRS = {"c1": ("experiments/tmlr_review/runs/c1", "data/imu_full", "experiments/signfix_rerun/imu", range(11, 21)), "c2": ("experiments/tmlr_review/runs/c2", "data/bailey2021_npy", "experiments/signfix_rerun/imu_bai", range(1, 11))}
# ---------- (1) embeddings from saved models ----------
if "1" in PARTS:
    for c, s in (("c1", 11), ("c1", 15), ("c2", 1), ("c2", 6)):
        new, D, old, _ = DIRS[c]; sp = split_imu_subjects(D, seed=s); sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in sp["train_files"]]
        meta = json.load(open(f"{D}/metadata.json"))["sessions"]; NV = int(meta[next(iter(meta))]["n_channels"]); ws = []
        for f in sp["test_files"]:
            d = sc.transform(np.load(f).astype(np.float32)); k = d.shape[0] // 30; ws.append(d[: k * 30].reshape(k, 30, NV))
        w = torch.as_tensor(np.concatenate(ws).astype(np.float32))
        for m in ("canon", "w0"):
            mod = torch.load(f"{new}/{m}_s{s}_fv/m.pt", weights_only=False)
            with torch.no_grad(): e = torch.cat([mod.forward(w[i:i + 1024]).mean(1) for i in range(0, len(w), 1024)]).numpy()
            check(f"(1) {c} {m}_s{s}_fv embedding vs ete.npy", float(np.abs(e - np.load(f"{new}/{m}_s{s}_fv/ete.npy")).max()), 0.0, 1e-5)
    P(f"(1) embeddings recomputed from the saved models for 8 runs: done")
# ---------- (2) probes refit ----------
if "2" in PARTS:
    for c, (new, D, old, seeds) in DIRS.items():
        if os.environ.get("VC") and c != os.environ["VC"]: continue
        for s in seeds:
            if os.environ.get("VS") and str(s) not in os.environ["VS"].split(","): continue
            L = np.load(f"{old}/labels_s{s}.npz"); ytr = (L["tr_speed"] * 4).round().astype(int); yte = (L["te_speed"] * 4).round().astype(int)
            for m in ("canon", "w0"):
                etr = np.load(f"{new}/{m}_s{s}_fv/etr.npy").astype(np.float32); ete = np.load(f"{new}/{m}_s{s}_fv/ete.npy").astype(np.float32)
                mu, sd = etr.mean(0), etr.std(0) + 1e-8
                lin = LogisticRegression(max_iter=3000, C=1.0).fit((etr - mu) / sd, ytr).predict((ete - mu) / sd) == yte
                rf = RandomForestClassifier(40, random_state=0, n_jobs=2).fit(((etr - mu) / sd)[::4], ytr[::4]).predict((ete - mu) / sd) == yte
                z = np.load(f"experiments/tmlr_review/cache/{c}/{m}_s{s}_fv.npz")
                n[0] += 2
                if not (np.array_equal(lin, z["correct_lin"]) and np.array_equal(rf, z["correct_rf"]) and np.array_equal(L["te_subj"], z["te_subj"])): fails.append(f"(2) {c} {m} s{s}"); P(f"FAIL (2) {c} {m} s{s}")
    P("(2) probes refit for all 40 gait runs: done")
# ---------- (3) gait contrasts ----------
if "3" in PARTS:
    KEY = {"canon": "canon_s{s}", "w0": "w0_s{s}", "fv": "canon_s{s}_fv", "fv_w0": "w0_s{s}_fv"}
    def subj(c, a, b, pr):
        acc = {}
        for s in DIRS[c][3]:
            za = np.load(f"experiments/tmlr_review/cache/{c}/{KEY[a].format(s=s)}.npz"); zb = np.load(f"experiments/tmlr_review/cache/{c}/{KEY[b].format(s=s)}.npz")
            for j in np.unique(za["te_subj"]):
                k = za["te_subj"] == j; acc.setdefault(int(j), []).append(za["correct_" + pr][k].mean() - zb["correct_" + pr][k].mean())
        return np.array([np.mean(acc[j]) for j in sorted(acc)])
    def perm(d):
        obs = abs(d.mean())
        if len(d) <= 16: return np.mean([abs((np.array(g) * d).mean()) >= obs - 1e-12 for g in itertools.product((-1, 1), repeat=len(d))])
        f = np.random.default_rng(4242).choice([-1., 1.], size=(200000, len(d))); return (1 + np.sum(np.abs((f * d).mean(1)) >= obs - 1e-12)) / 200001
    for c in ("c1", "c2"):
        for m in KEY:
            for pr in ("lin", "rf"):
                a = np.mean([np.load(f"experiments/tmlr_review/cache/{c}/{KEY[m].format(s=s)}.npz")["correct_" + pr].mean() for s in DIRS[c][3]]); check(f"(3) {c} {m} {pr} split mean", a, R[c]["acc"][m][pr][0], 1e-12)
        for a, b in (("canon", "fv"), ("w0", "fv_w0"), ("fv", "fv_w0"), ("canon", "w0")):
            ps = []; ds = {}
            for pr in ("lin", "rf"):
                d = subj(c, a, b, pr); ds[pr] = d; ps.append(perm(d)); rep = R[c][f"{a}-{b}|{pr}"]
                check(f"(3) {c} {a}-{b} {pr} mean", d.mean(), rep["mean"], 1e-12); check(f"(3) {c} {a}-{b} {pr} p", ps[-1], rep["p"], max(0.003, 0.15 * rep["p"]))
                rng = np.random.default_rng(777); bs = d[rng.integers(0, len(d), (20000, len(d)))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
                check(f"(3) {c} {a}-{b} {pr} CI lo", lo, rep["lo"], 0.007); check(f"(3) {c} {a}-{b} {pr} CI hi", hi, rep["hi"], 0.007)
            for pr, h in zip(("lin", "rf"), holm(ps)):
                rep = R[c][f"{a}-{b}|{pr}"]; n[0] += 1
                if (h < 0.05) != (rep["holm"] < 0.05): fails.append(f"(3) {c} {a}-{b} {pr} decision"); P(f"FAIL decision {c} {a}-{b} {pr}: {h} vs {rep['holm']}")
    P("(3) gait contrasts: done")
# ---------- (4) reach ----------
if "4" in PARTS:
    RC = "experiments/tmlr_review/cache/reach"; T3 = ("phase", "reach_trend", "speed"); RK = {"canon": "canon", "w0": "w0", "fv": "fv", "fv_w0": "fv_w0"}
    _A = {}
    def _arr(name, t, s):
        k = (name, t, s)
        if k not in _A: z = np.load(f"{RC}/{name}_s{s}.npz"); _A[k] = (z["y_" + t].astype(float), z["p0_" + t].astype(float), z["eid"].astype(int))
        return _A[k]
    def r2_split(name, t, s, epw=None):
        y, p, e = _arr(name, t, s)
        wts = np.ones(len(y)) if epw is None else epw[e]
        if wts.sum() == 0: return np.nan
        ym = (wts * y).sum() / wts.sum(); return 1 - (wts * (y - p) ** 2).sum() / (wts * (y - ym) ** 2).sum()
    for m in RK:
        for t in T3: check(f"(4) reach {m} {t} mean R2", np.mean([r2_split(RK[m], t, s) for s in range(1, 11)]), R["reach"]["probe_means"][m][t], 1e-6)  # float32 cached predictions summed in float64 here: ~1e-8 rounding differences
    eps = sorted({int(x) for s in range(1, 11) for x in np.unique(np.load(f"{RC}/canon_s{s}.npz")["eid"])}); rng = np.random.default_rng(99)
    draws = [np.bincount(rng.integers(0, len(eps), len(eps)), minlength=len(eps)) for _ in range(2000)]
    for a, b in (("canon", "fv"), ("w0", "fv_w0"), ("fv", "fv_w0")):
        ps = []
        for t in T3:
            d0 = np.mean([r2_split(RK[a], t, s) - r2_split(RK[b], t, s) for s in range(1, 11)]); check(f"(4) reach {a}-{b} {t} mean", d0, R["reach"][f"{a}-{b}|{t}"]["mean"], 1e-6)
            bs = []
            for cnt in draws:
                w = np.zeros(max(eps) + 1); w[np.array(eps)] = cnt; bs.append(np.nanmean([r2_split(RK[a], t, s, w) - r2_split(RK[b], t, s, w) for s in range(1, 11)]))
            bs = np.array(bs); ps.append(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1 / len(bs)))
        for t, h in zip(T3, holm(ps)):
            rep = R["reach"][f"{a}-{b}|{t}"]; n[0] += 1
            if (h < 0.05) != (rep["holm"] < 0.05): fails.append(f"(4) reach {a}-{b} {t} decision"); P(f"FAIL/BORDERLINE decision reach {a}-{b} {t}: independent Holm {h:.4f} (2,000 draws) vs reported {rep['holm']:.4f}")
    P("(4) reach probes: done")
# ---------- (5) reconstruction ----------
if "5" in PARTS:
    RUN = {"reach": ("experiments/signfix_rerun/seeds", "experiments/tmlr_review/runs/reach", range(1, 11)), "c1": ("experiments/signfix_rerun/imu", "experiments/tmlr_review/runs/c1", range(11, 21)), "c2": ("experiments/signfix_rerun/imu_bai", "experiments/tmlr_review/runs/c2", range(1, 11))}
    for ds, (old, new, seeds) in RUN.items():
        path = {"canon": old + "/canon_s{s}", "w0": old + "/w0_s{s}", "fv": new + "/canon_s{s}_fv", "fv_w0": new + "/w0_s{s}_fv"}
        for key in ("test_mse", "r2_median"):
            v = {m: np.array([json.load(open(path[m].format(s=s) + "/result.json"))[key] for s in seeds]) for m in path}
            for m in path: check(f"(5) {ds} {m} {key} mean", v[m].mean(), R[ds]["recon"][f"{key}|means"][m][0], 1e-9)
            for a, b in (("canon", "fv"), ("w0", "fv_w0"), ("fv", "fv_w0")): check(f"(5) {ds} {a}-{b} {key}", (v[a] - v[b]).mean(), R[ds]["recon"][f"{key}|{a}-{b}"][0], 1e-9)
P(f"\n{n[0]} checks; " + ("ALL PASSED" if not fails else f"FAILURES: {fails}"))
open(f"experiments/tmlr_review/out/r20_verify_part{PARTS}.txt", "w").write("\n".join(out))
