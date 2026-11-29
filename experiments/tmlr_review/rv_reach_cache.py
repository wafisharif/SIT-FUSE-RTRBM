"""Reach study (100 episodes, T=20): per-window probe predictions for every stored model, original and frame-shuffled test windows (PREREGISTRATION_17: R3 reach, R5, R6, R2).
Protocol copied from experiments/signfix_rerun/seed_run.py and baseline_run.py (split by np.random.seed(seed) permutation of the sorted episode files, 70/15/15; StandardScaler fit on train
episodes; windows of T=20 stride 1; ridge alpha 1 on z-scored train+val embeddings -> targets phase, speed, reach_trend on test windows).
Cache: experiments/tmlr_review/cache/reach/{name}_s{seed}.npz with eid (episode id of every test window), y_{target}, p0_{target} (original), pa_{target} (shuffled test, probe on original
embeddings), pb_{target} (shuffled train+val and test), rel_change.  Gate: the original-window probe R^2 recomputed here equals result.json['probe_r2'].
usage: rv_reach_cache.py MANIFEST [BUDGET_S]"""
import os, sys, json, glob, time
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, f"{REPO}/experiments/signfix_rerun")
import baselines_lib as BL
T = 20; NV = 80; TARGETS = ("phase", "speed", "reach_trend")
SEEDS = list(range(1, 11)); CACHE = "experiments/tmlr_review/cache/reach"; os.makedirs(CACHE, exist_ok=True)
OLDS, NEWR, BASE = "experiments/signfix_rerun/seeds", "experiments/tmlr_review/runs/reach", "experiments/signfix_rerun/baselines/real"
_cache = {}


def win(d):
    n = d.shape[0] - T + 1; return np.stack([d[i:i + T] for i in range(n)]).astype(np.float32)


def split(seed):
    if seed in _cache: return _cache[seed]
    files = sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy")); np.random.seed(seed); idx = np.random.permutation(len(files)); ntr = int(.7 * len(files)); nv = int(.85 * len(files))
    trf, vaf, tef = [files[i] for i in idx[:ntr]], [files[i] for i in idx[ntr:nv]], [files[i] for i in idx[nv:]]
    sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in trf]
    def build(fs):
        ws = [win(sc.transform(np.load(f).astype(np.float32))) for f in fs]
        return np.concatenate(ws), np.concatenate([np.linspace(0, 1, len(w)) for w in ws]), np.concatenate([np.full(len(w), int(os.path.basename(f)[8:-4])) for w, f in zip(ws, fs)])
    trw, _, _ = build(trf); tvw, tvph, _ = build(trf + vaf); tew, teph, teid = build(tef)
    def tg(w, ph):
        return {"phase": ph, "speed": np.abs(w[:, :, 20:40]).mean((1, 2)), "reach_trend": w[:, -5:, 43:46].mean((1, 2)) - w[:, :5, 43:46].mean((1, 2))}
    rng = np.random.default_rng(20_000 + seed)
    ptv = np.stack([rng.permutation(T) for _ in range(len(tvw))]); pte = np.stack([rng.permutation(T) for _ in range(len(tew))])
    shuf = lambda w, p: np.take_along_axis(w, p[:, :, None], axis=1)
    out = dict(trw=trw, tvw=tvw, tew=tew, ttr=tg(tvw, tvph), tte=tg(tew, teph), teid=teid, tvw_s=shuf(tvw, ptv), tew_s=shuf(tew, pte))
    _cache.clear(); _cache[seed] = out; return out


def embedder(kind, path, seed, trw):
    if kind == "rbm":
        m = torch.load(f"{path}/m.pt", weights_only=False)
        def f(w):
            with torch.no_grad(): return torch.cat([m.forward(torch.as_tensor(w[s:s + 1024])).mean(1) for s in range(0, len(w), 1024)]).numpy()
        return f
    if kind in ("mlp_ae", "gru_ae"):
        net = BL.TORCH[kind](NV, T); ck = torch.load(f"{path}/ck.pt", weights_only=False); net.load_state_dict(ck["net"]); return BL.TorchWrap(net).embed
    if kind in ("pca_win", "pca_frame"): return BL.LINEAR[kind](NV, T).fit(trw).embed
    raise KeyError(kind)


def run_one(name, kind, path, seed):
    out = f"{CACHE}/{name}_s{seed}.npz"
    if os.path.exists(out): return "cached"
    S = split(seed); f = embedder(kind, path, seed, S["trw"])
    etv, ete, etv_s, ete_s = f(S["tvw"]), f(S["tew"]), f(S["tvw_s"]), f(S["tew_s"])
    stored = json.load(open(f"{path}/result.json"))["probe_r2"]
    def fit_pred(etr, ytr_d, ete_):
        mu, sd = etr.mean(0), etr.std(0) + 1e-8
        return {k: Ridge(alpha=1.0).fit((etr - mu) / sd, ytr_d[k]).predict((ete_ - mu) / sd) for k in TARGETS}
    p0, pa, pb = fit_pred(etv, S["ttr"], ete), fit_pred(etv, S["ttr"], ete_s), fit_pred(etv_s, S["ttr"], ete_s)
    r2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    dev = max(abs(r2(S["tte"][k], p0[k]) - stored[k]) for k in TARGETS)
    assert dev < 1e-4, (name, seed, dev)  # float32 vs stored; PCA/AE refits and BLAS builds can differ in the 6th digit
    arrs = {"eid": S["teid"], "rel_change": np.linalg.norm(ete_s - ete) / np.linalg.norm(ete), "gate_dev": dev, "dim": ete.shape[1]}
    for k in TARGETS: arrs[f"y_{k}"], arrs[f"p0_{k}"], arrs[f"pa_{k}"], arrs[f"pb_{k}"] = S["tte"][k], p0[k], pa[k], pb[k]
    np.savez_compressed(out, **arrs); return f"dev {dev:.1e} rel_change {arrs['rel_change']:.2e}"


def models(seeds=SEEDS):
    J = []
    for s in seeds:
        for name, kind, path in (
            ("canon", "rbm", f"{OLDS}/canon_s{s}"), ("w0", "rbm", f"{OLDS}/w0_s{s}"), ("canon_wp1", "rbm", f"{OLDS}/canon_wp1_s{s}"),
            ("canon_wp1@lr0.3", "rbm", f"{OLDS}/canon_wp1_s{s}_lr03"), ("w0@lr0.3", "rbm", f"{OLDS}/w0_s{s}_lr03"), ("canon_wp01", "rbm", f"{NEWR}/canon_wp01_s{s}"),
            ("pca_win", "pca_win", f"{BASE}/pca_win_s{s}"), ("pca_frame", "pca_frame", f"{BASE}/pca_frame_s{s}"), ("mlp_ae", "mlp_ae", f"{BASE}/mlp_ae_s{s}"), ("gru_ae", "gru_ae", f"{BASE}/gru_ae_s{s}")):
            J.append((f"{name}", name, kind if kind != "rbm" else "rbm", path, s))
    return J


def nested():
    """new reach runs of PREREGISTRATION_17 R2 (lr neighbours): directories canon_s{s}_lr0.3 / _lr3, w0_s{s}_lr3 under runs/reach."""
    J = []
    for s in SEEDS:
        for dn in ("canon_s%d_lr0.3", "canon_s%d_lr3", "w0_s%d_lr3"):
            d = f"{NEWR}/{dn % s}"
            if os.path.exists(f"{d}/result.json") and os.path.exists(f"{d}/m.pt"):
                nm = dn.split("_s")[0] + "@lr" + dn.split("_lr")[1]; J.append((nm, nm, "rbm", d, s))
    return J


def fv():
    """PREREGISTRATION_20: fixed-variance (sigma frozen at 1 for all 30 epochs) canonical and W'=0 reach runs, runs/reach/{canon,w0}_s{s}_fv -> cache names fv, fv_w0."""
    J = []
    for s in SEEDS:
        for dn, nm in (("canon_s%d_fv", "fv"), ("w0_s%d_fv", "fv_w0")):
            J.append((nm, nm, "rbm", f"{NEWR}/{dn % s}", s))
    return J


if __name__ == "__main__":
    man = sys.argv[1]; budget = float(sys.argv[2]) if len(sys.argv) > 2 else 150; t0 = time.time(); n = 0
    J = {"models": models, "nested": nested, "fv": fv}[man]()
    for name, _, kind, path, s in J:
        if time.time() - t0 > budget: print("TIME_BUDGET_REACHED"); break
        res = json.load(open(f"{path}/result.json")) if os.path.exists(f"{path}/result.json") else None
        if res is None or res.get("diverged"): print("SKIP", name, s, "no result / diverged"); continue
        if kind == "rbm" and not os.path.exists(f"{path}/m.pt"): print("SKIP", name, s, "no m.pt"); continue
        kk = kind if kind == "rbm" else name
        r = run_one(f"{name}", kk, path, s)
        if r != "cached": n += 1; print(name, s, r, flush=True)
    print("done", len(J), "entries,", n, "computed,", int(time.time() - t0), "s")
