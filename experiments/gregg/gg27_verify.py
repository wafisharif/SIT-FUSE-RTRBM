"""PREREGISTRATION_27 verification (independent code paths). Prints PASS/FAIL per check -> gg/p27_verify.txt
V1 C7/S0 and J12/S0 reproduce the stored batch 26 evaluations (<= 0.01 points)
V2 per-frame error files reproduce the JSON summaries
V3 new models: visible units = level channels, 30 epochs, same training windows as the full-channel model
V4 corruption: S0 untouched; injected offset / noise / drift SDs match the specification (within 10 %)
V5 stride non-stationarity recomputed from frame counts agrees with the linear-fit index
V6 every registered statistic recomputed with separate code (pandas means, bit-enumerated sign flips, own Holm)"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G

OUT = f"{HERE}/gg"
LOG = []
LEVELS = {"C7": [0, 1, 2, 3, 4, 5, 6], "C4": [0, 2, 4, 6], "C2": [2, 4], "C1": [2],
          "J12": list(range(12)), "J7": [0, 1, 5, 6, 7, 9, 11], "J2": [5, 9], "J1": [5]}


def check(name, ok, detail=""):
    LOG.append(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print(LOG[-1], flush=True)


def v1():
    for lv, ref, mp in (("C7", "eval_SEG7_own_harmonic_f{}.json", {"AO-thigh": "AO-thigh"}),
                        ("J12", "eval_harmonic_f{}.json", {"AO-hip": "AO-hip"})):
        mx = 0.0
        for f in range(1, 6):
            a = json.load(open(f"{OUT}/p27_{lv}_S0_f{f}.json")); b = json.load(open(f"{OUT}/{ref.format(f)}"))
            for lab in ("X", "X-w0", "LIN", "AO-fused", *mp):
                for s in a["test"]:
                    for g, v in a["est"][lab][s]["R"].items():
                        w = b["est"][mp.get(lab, lab)][s]["R"][g]
                        if v[0] is not None:
                            mx = max(mx, abs(v[0] - w[0])); assert v[2] == w[2], (lv, f, lab, s, g, v[2], w[2])
        check(f"V1 {lv}/S0 reproduces {ref.format('*')}", mx <= 0.01, f"max |diff| {mx:.5f} points; frame counts identical")


def v2():
    mx, n = 0.0, 0
    for fn in sorted(os.listdir(OUT)):
        if not (fn.startswith("p27_") and fn.endswith(".json")) or fn in ("p27_verdicts.json", "p27_ladderA.json"):
            continue
        e = json.load(open(f"{OUT}/{fn}")); z = np.load(f"{OUT}/{fn[:-5]}.npz")
        for s in e["test"]:
            dec = np.isin(z[f"{s}|grp"], G.DECISION)
            for lab in e["est"]:
                mx = max(mx, abs(float(z[f"{lab}|{s}|err"][dec].astype(np.float64).mean()) - e["est"][lab][s]["R"]["ALL"][0])); n += 1
    check("V2 per-frame errors reproduce JSON overall means", mx < 1e-4, f"{n} estimator-participant pairs, max |diff| {mx:.2e}")


def v3():
    import torch
    bad = []
    for lv in ("C4", "C2", "C1", "J7", "J2", "J1"):
        full = "models_SEG7" if lv.startswith("C") else "models"
        for f in range(1, 6):
            nref = json.load(open(f"{OUT}/{full}/canon_wp1_f{f}/done.json"))["n_windows"]
            for m in ("canon_wp1", "w0"):
                d = f"{OUT}/models_27/{lv}/{m}_f{f}"; h = json.load(open(f"{d}/h.json")); done = json.load(open(f"{d}/done.json"))
                mod = torch.load(f"{d}/m.pt", weights_only=False)
                ok = (mod.W.shape[0] == len(LEVELS[lv]) or mod.W.shape[1] == len(LEVELS[lv])) and h["epoch"] == 30 and \
                     h["n_windows"] == nref and h["cols"] == LEVELS[lv] and not done.get("diverged")
                if m == "w0":
                    ok &= float(mod.W_prime.detach().abs().max()) == 0.0
                if not ok:
                    bad.append(f"{lv}/{m}/f{f}")
    check("V3 new models: channels, 30 epochs, same windows, W'=0 for w0, no divergence", not bad, ", ".join(bad))


def v4():
    import gg27
    spec = gg27.SEVERITY; res = {}
    for sv in ("S0", "S1", "S2", "S3"):
        sn, sb, sd = spec[sv]; e0, dif, lag = [], [], []
        for s in G.SUBJ:
            for i, t in enumerate(G.subject_seg(s)):
                P = t["P"]; Q = gg27.corrupt(P, s, i, sv); e = Q.astype(np.float64) - P
                if sv == "S0":
                    if not np.array_equal(Q, P):
                        res["S0"] = False
                    continue
                e0.append(e[0]); dif.append(np.diff(e, axis=0).ravel())
                if len(e) > 700:
                    lag.append((e[600:] - e[:-600]).ravel())
        if sv == "S0":
            res.setdefault("S0", True); continue
        dif = np.concatenate(dif); lag = np.concatenate(lag)
        sn_hat = np.sqrt(max(dif.var() - sd ** 2 / 60, 0) / 2)
        sd_hat = np.sqrt(max(lag.var() - 2 * sn ** 2, 0) / 10.0)          # var = 2 sn^2 + sd^2 * 600/60
        sb_hat = np.sqrt(max(np.concatenate(e0).var() - sn ** 2 - sd ** 2 / 60, 0))
        res[sv] = all(abs(h / x - 1) < 0.10 for h, x in ((sn_hat, sn), (sd_hat, sd), (sb_hat, sb)))
        LOG.append(f"      {sv}: noise {sn_hat:.3f}/{sn}  drift {sd_hat:.4f}/{sd}  offset {sb_hat:.2f}/{sb}")
    check("V4 corruption: S0 untouched and S1-S3 SDs within 10 % of the specification", all(res.values()), json.dumps(res))


def v5():
    import gg27_report as Rp
    agree, cors = [], []
    for s in G.SUBJ:
        for t in G.subject(s):
            ph = t["phR"]; fr, sid = Rp.stride_index(ph)
            # second method: duration = number of labelled frames in the stride / 60 (phase resets mark boundaries)
            T = {}
            for k in np.unique(sid[sid >= 0]):
                T[k] = (sid == k).sum() / 60.0
            alt = np.full(len(ph), np.nan)
            for k in T:
                if k - 1 in T and np.isfinite(fr[sid == k]).all():
                    alt[sid == k] = abs(np.log(T[k] / T[k - 1]))
            m = np.isfinite(fr) & np.isfinite(alt)
            if m.sum() > 50:
                agree.append(np.mean(np.abs(fr[m] - alt[m]) < 0.04)); cors.append(np.corrcoef(fr[m], alt[m])[0, 1] if fr[m].std() > 0 else 1)
    a = float(np.mean(agree))
    check("V5 stride index agrees with the frame-count method", a > 0.95, f"mean share within 0.04: {a:.3f}; median r {np.nanmedian(cors):.3f}")


def _bits_p(d):
    n = len(d); obs = abs(d.mean()); hit = 0
    for k in range(2 ** n):
        sg = np.array([1 if (k >> j) & 1 else -1 for j in range(n)])
        hit += abs((sg * d).mean()) >= obs - 1e-12
    return hit / 2 ** n


def _holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); out = [0] * m; prev = 0
    for r, i in enumerate(order):
        prev = max(prev, min(1.0, (m - r) * ps[i])); out[i] = prev
    return out


def v6():
    V = json.load(open(f"{OUT}/p27_verdicts.json"))
    rows = []
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith("p27_") and fn.endswith(".json") and fn.count("_") == 3:
            e = json.load(open(f"{OUT}/{fn}")); _, lv, sv, _f = fn[:-5].split("_")
            for lab in e["est"]:
                for s in e["test"]:
                    rows.append(dict(level=lv, sev=sv, est=lab, subj=s, err=e["est"][lab][s]["R"]["ALL"][0]))
    df = pd.DataFrame(rows).pivot_table(index=["level", "sev", "subj"], columns="est", values="err")
    sl = lambda M: np.polyfit(np.arange(M.shape[1]), M.T, 1)[0]
    dl = lambda lv, sv="S0": (df.loc[(lv, sv)]["X-w0"] - df.loc[(lv, sv)]["X"]).reindex(G.SUBJ).values
    A = json.load(open(f"{OUT}/p27_ladderA.json"))["J12"]
    DA = np.array([[A[s]["X-w0"][j] - A[s]["X"][j] for j in range(3)] for s in G.SUBJ])
    mine = {"C": [sl(np.stack([dl(l) for l in ("C7", "C4", "C2", "C1")], 1)), dl("C1"),
                  (df.loc[("C1", "S0")]["AO-thigh"] - df.loc[("C1", "S0")]["X"]).reindex(G.SUBJ).values,
                  (df.loc[("C1", "S0")]["LIN"] - df.loc[("C1", "S0")]["X"]).reindex(G.SUBJ).values],
            "J": [sl(np.stack([dl(l) for l in ("J12", "J7", "J2", "J1")], 1)), dl("J1")],
            "A": [sl(DA), DA[:, 2]],
            "B": [sl(np.stack([dl("C7", s) for s in ("S0", "S1", "S2", "S3")], 1)),
                  (df.loc[("C7", "S2")]["AO-thigh"] - df.loc[("C7", "S2")]["X"]).reindex(G.SUBJ).values,
                  (df.loc[("C7", "S2")]["LIN"] - df.loc[("C7", "S2")]["X"]).reindex(G.SUBJ).values]}
    bad = []
    for fam, ds in mine.items():
        ps = [_bits_p(d) for d in ds]; hp = _holm(ps)
        for (name, t), d, p, h in zip(V[fam].items(), ds, ps, hp):
            rng = np.random.RandomState(0); bm = np.array([d[rng.randint(0, 10, 10)].mean() for _ in range(10000)])
            lo, hi = np.percentile(bm, [2.5, 97.5])
            sup = h < 0.05 and lo > 0
            if not (abs(d.mean() - t["mean"]) < 1e-9 and abs(p - t["p"]) < 1e-12 and abs(h - t["holm"]) < 1e-12 and sup == t["supported"]
                    and abs(lo - t["ci"][0]) < 1e-9 and abs(hi - t["ci"][1]) < 1e-9):
                bad.append(name)
    check("V6 all registered statistics recomputed independently", not bad, ", ".join(bad))


if __name__ == "__main__":
    for fn in sys.argv[1:] or ["v1", "v2", "v3", "v4", "v5", "v6"]:
        globals()[fn]()
    open(f"{OUT}/p27_verify.txt", "a").write("\n".join(LOG) + "\n")
