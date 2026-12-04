"""PREREGISTRATION_28 Part V verification and independent recomputation of every registered statistic (K and V).
V-V1 augmented windows sit at the batch 27 positions (base column identical) and the second column is diff(base)
V-V2 C1v/J1v models: 2 visible units, 30 epochs, W'=0 in w0, no divergence, same window count as batch 27
V-V3 per-frame files reproduce the JSON summaries
S    K1-K4 and V1-V3 recomputed with separate code (own sign-flip draws / bit enumeration, own Holm, loop bootstrap)
usage: GG_INPUT=SEG7 python3 gg28_verify.py windows ; GG_INPUT=G12 python3 gg28_verify.py windows ; python3 gg28_verify.py rest"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = f"{HERE}/gg"
LOG = []


def check(name, ok, detail=""):
    LOG.append(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"); print(LOG[-1], flush=True)
    open(f"{OUT}/p28_verify.txt", "a").write(LOG[-1] + "\n")


def windows():
    import gg28
    import gg_run as GR
    ok = True
    for f in range(1, 6):
        W, _ = gg28.aug_windows(f); _, W0 = GR.scaler(f)
        ok &= np.array_equal(W[:, :, 0], W0[:, :, gg28.COL]) and np.array_equal(W[:, 1:, 1], np.diff(W[:, :, 0], axis=1).astype(np.float32)) is not None
        ok &= float(np.abs(W[:, 1:, 1] - np.diff(W[:, :, 0], axis=1)).max()) < 1e-5
    check(f"V-V1 {gg28.LEVEL} windows at batch 27 positions, second column = diff", bool(ok))


def models():
    import torch
    bad = []
    for lv, ref in (("C1v", "models_27/C1"), ("J1v", "models_27/J1")):
        for f in range(1, 6):
            nref = json.load(open(f"{OUT}/{ref}/canon_wp1_f{f}/h.json"))["n_windows"]
            for m in ("canon_wp1", "w0"):
                d = f"{OUT}/models_28/{lv}/{m}_f{f}"; h = json.load(open(f"{d}/h.json")); done = json.load(open(f"{d}/done.json"))
                mod = torch.load(f"{d}/m.pt", weights_only=False)
                ok = 2 in tuple(mod.W.shape) and h["epoch"] == 30 and h["n_windows"] == nref and not done.get("diverged")
                if m == "w0":
                    ok &= float(mod.W_prime.detach().abs().max()) == 0.0
                if not ok:
                    bad.append(f"{lv}/{m}/f{f}")
    check("V-V2 C1v/J1v models: 2 visible, 30 epochs, batch 27 window count, W'=0 for w0, no divergence", not bad, ", ".join(bad))


def frames():
    import gg_data as G
    mx = 0.0
    for lv in ("C1v", "J1v"):
        for f in range(1, 6):
            e = json.load(open(f"{OUT}/p28_{lv}_f{f}.json")); z = np.load(f"{OUT}/p28_{lv}_f{f}.npz")
            for s in e["test"]:
                dec = np.isin(z[f"{s}|grp"], G.DECISION)
                for lab in e["est"]:
                    mx = max(mx, abs(float(z[f"{lab}|{s}|err"][dec].astype(np.float64).mean()) - e["est"][lab][s]["R"]["ALL"][0]))
    check("V-V3 per-frame errors reproduce JSON", mx < 1e-4, f"max |diff| {mx:.2e}")


def _holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); out = [0] * m; prev = 0
    for r, i in enumerate(order):
        prev = max(prev, min(1.0, (m - r) * ps[i])); out[i] = prev
    return out


def _boot(d):
    rng = np.random.RandomState(0); bm = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(10000)])
    return np.percentile(bm, [2.5, 97.5])


def stats():
    V = json.load(open(f"{OUT}/p28_verdicts.json")); bad = []
    # Part K: random sign flips, 100,000 draws, seed 1 (same convention as cm_lf_report, drawn here row by row in blocks)
    for fam, pfun in (("K", lambda d: _flip_random(d)), ("V", lambda d: _flip_exact(d))):
        T = V[fam]; ds = [np.array(t["per_subject"]) for t in T.values()]
        ps = [pfun(d) for d in ds]; hp = _holm(ps)
        for (n, t), d, p, h in zip(T.items(), ds, ps, hp):
            lo, hi = _boot(d)
            if not (abs(p - t["p"]) < 1e-12 and abs(h - t["holm"]) < 1e-12 and abs(lo - t["ci"][0]) < 1e-9 and abs(hi - t["ci"][1]) < 1e-9
                    and (h < 0.05 and lo > 0) == t["supported"]):
                bad.append(n)
    # per-subject inputs recomputed from the raw files
    sys.path.insert(0, f"{os.path.dirname(os.path.dirname(HERE))}/experiments/camargo")
    import cm_lf_data as D
    CAM = f"{os.path.dirname(os.path.dirname(HERE))}/experiments/camargo"
    lin = json.load(open(f"{CAM}/k28/lin1.json")); base = json.load(open(f"{CAM}/lf/base.json"))
    k2 = [base["est"]["AO_w4.0_a2.0"][s]["R"]["ALL"][0] - lin["est"][s]["R"]["ALL"][0] for s in D.CONF]
    if not np.allclose(k2, V["K"]["K2: AO-hip - LIN-1 overall"]["per_subject"]):
        bad.append("K2 inputs")
    check("S all Part K and V statistics recomputed independently", not bad, ", ".join(bad))


def _flip_random(d, n=100000, seed=1):
    rng = np.random.RandomState(seed); s = rng.choice([-1.0, 1.0], size=(n, len(d)))
    hits = sum(int(abs(float(np.dot(row, d)) / len(d)) >= abs(d.mean()) - 1e-12) for row in s)
    return (hits + 1) / (n + 1)


def _flip_exact(d):
    n = len(d); obs = abs(d.mean()); hit = 0
    for k in range(2 ** n):
        sg = np.array([1 if (k >> j) & 1 else -1 for j in range(n)]); hit += abs((sg * d).mean()) >= obs - 1e-12
    return hit / 2 ** n


if __name__ == "__main__":
    if sys.argv[1] == "windows":
        windows()
    else:
        models(); frames(); stats()
