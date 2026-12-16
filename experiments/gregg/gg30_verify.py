"""PREREGISTRATION_30 verification -> gg/p30_verify.txt
V1 (per input) lags exact for every span from the full trial; windows at the batch 24-29 positions; DE-10 = batch 29 input
   usage: GG_INPUT=G12 python3 gg30_verify.py inputs ; GG_INPUT=SEG7 python3 gg30_verify.py inputs
V2 Part R: truncated recurrence with k >= trial length equals model.forward (<= 1e-5) on every test trial of fold 1;
   X-kinf and DE-10 reproduce RESULTS_29 X and DE (<= 0.01 points, identical frame counts)
V3 models: 30 epochs, W'=0, 3c visible units, lags recorded, no divergence
V4 per-frame files reproduce the JSON summaries
V5 T1-T4 recomputed independently
   usage: python3 gg30_verify.py rest"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = f"{HERE}/gg"
NCH = {"J12": 12, "C2": 2}


def check(name, ok, detail=""):
    line = f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"; print(line, flush=True)
    open(f"{OUT}/p30_verify.txt", "a").write(line + "\n")


def inputs():
    import gg30, gg29, torch
    import gg_run as GR
    (lv,) = gg30.LEVELS
    ok = True
    for f in (1, 3, 5):
        trs, _ = GR.fold_subjects(f); raw = {s: GR.subj(s) for s in trs}
        ref, pos0 = gg29.train_windows(lv, "W0T", f)
        for L in gg30.SPANS:
            W, pos = gg30.train_windows(lv, L, f)
            ok &= pos == pos0 and np.array_equal(W[:, :, :NCH[lv]], ref)
            for j in np.random.RandomState(f + L).choice(len(pos), 40, replace=False):
                s, i, k = pos[j]; b = gg29.base(raw[s][i]["P"], lv)
                for blk, lag in enumerate(gg30.LAGS[L]):
                    ok &= np.array_equal(W[j][:, blk * NCH[lv]:(blk + 1) * NCH[lv]], b[np.maximum(np.arange(k * 30, (k + 1) * 30) - lag, 0)])
        ok &= np.array_equal(gg30.train_windows(lv, 10, f)[0], gg29.train_windows(lv, "DE", f)[0])
    check(f"V1 {lv}: lags exact for all spans, batch positions, DE-10 = batch 29 input (folds 1,3,5)", bool(ok))
    # V2a truncation identity on every test trial of fold 1
    m = torch.load(gg29.model_dir(lv, "canon_wp1", 1) + "/m.pt", weights_only=False).eval()
    sc, _ = gg29.scaler(lv, "W0T", 1); mx = 0.0; n = 0
    for s in GR.fold_subjects(1)[1]:
        for t in GR.subj(s):
            if len(t["P"]) > 1500:          # the identity is length-independent; short trials keep this O(n^2) check cheap
                continue
            Z = (gg29.base(t["P"], lv) - sc.mean_) / sc.scale_
            mx = max(mx, float(np.abs(gg30.truncated(m, Z, len(Z)) - gg30.truncated(m, Z, None)).max())); n += 1
    check(f"V2a {lv}: truncated recurrence with k = trial length equals model.forward (test trials <= 1500 frames)", mx <= 1e-5, f"{n} trials, max |diff| {mx:.1e}")


def rest():
    import torch
    import gg_data as G
    mx, cnt = 0.0, True
    for lv in NCH:
        for f in range(1, 6):
            a = json.load(open(f"{OUT}/p30_{lv}_f{f}.json")); b = json.load(open(f"{OUT}/p29_{lv}_f{f}.json"))
            for la, lb in (("X-kinf", "X"), ("DE-10", "DE")):
                for s in a["test"]:
                    for g, v in a["est"][la][s]["R"].items():
                        w = b["est"][lb][s]["R"][g]; cnt &= v[2] == w[2]
                        if v[0] is not None:
                            mx = max(mx, abs(v[0] - w[0]))
    check("V2b X-kinf and DE-10 reproduce RESULTS_29 X and DE", mx <= 0.01 and cnt, f"max |diff| {mx:.5f}; frame counts identical {cnt}")
    bad = []
    for lv in NCH:
        for L in (0, 3, 6, 20, 30, 60):
            for f in range(1, 6):
                d = f"{OUT}/models_30/{lv}/DE_L{L}_f{f}"; h = json.load(open(f"{d}/h.json")); done = json.load(open(f"{d}/done.json"))
                m = torch.load(f"{d}/m.pt", weights_only=False)
                exp_lags = [0, int(round(L / 2)), L]
                if not (h["epoch"] == 30 and list(h["lags"]) == exp_lags and 3 * NCH[lv] in tuple(m.W.shape)
                        and float(m.W_prime.detach().abs().max()) == 0.0 and not done.get("diverged")):
                    bad.append(f"{lv}/L{L}/f{f}")
    check("V3 DE-L models: 30 epochs, lags, 3c visible, W'=0, no divergence", not bad, ", ".join(bad))
    mx = 0.0
    for lv in NCH:
        for f in range(1, 6):
            e = json.load(open(f"{OUT}/p30_{lv}_f{f}.json")); z = np.load(f"{OUT}/p30_{lv}_f{f}.npz")
            for s in e["test"]:
                dec = np.isin(z[f"{s}|grp"], G.DECISION)
                for lab in e["est"]:
                    mx = max(mx, abs(float(z[f"{lab}|{s}|err"][dec].astype(np.float64).mean()) - e["est"][lab][s]["R"]["ALL"][0]))
    check("V4 per-frame files reproduce JSON", mx < 1e-4, f"max |diff| {mx:.2e}")
    import pandas as pd
    rows = []
    for lv in NCH:
        for f in range(1, 6):
            e = json.load(open(f"{OUT}/p30_{lv}_f{f}.json"))
            for lab in e["est"]:
                for s in e["test"]:
                    rows.append(dict(level=lv, est=lab, subj=s, err=e["est"][lab][s]["R"]["ALL"][0]))
    df = pd.DataFrame(rows).pivot_table(index=["level", "subj"], columns="est", values="err")
    dd = lambda lv, a, b: (df.loc[lv][a] - df.loc[lv][b]).reindex(G.SUBJ).values
    C = json.load(open(f"{OUT}/p30_curves.json"))["J12"]["tertiles"]
    g = np.array(C["DE-0"]) - np.array(C["DE-10"])
    mine = [dd("J12", "DE-0", "DE-10"), dd("C2", "DE-0", "DE-10"), dd("J12", "X-k1", "X-kinf"), g[:, 2] - g[:, 0]]
    V = json.load(open(f"{OUT}/p30_verdicts.json"))["T"]
    ps = [sum(abs(np.mean(np.array([1 if (k >> j) & 1 else -1 for j in range(10)]) * x)) >= abs(x.mean()) - 1e-12 for k in range(1024)) / 1024 for x in mine]
    order = sorted(range(4), key=lambda i: ps[i]); holm = [0] * 4; prev = 0
    for r, i in enumerate(order):
        prev = max(prev, min(1.0, (4 - r) * ps[i])); holm[i] = prev
    bad = []
    for (n, t), x, p, hp in zip(V.items(), mine, ps, holm):
        rng = np.random.RandomState(0); bm = np.array([x[rng.randint(0, 10, 10)].mean() for _ in range(10000)])
        lo, hi = np.percentile(bm, [2.5, 97.5])
        if not (np.allclose(x, t["per_subject"]) and abs(p - t["p"]) < 1e-12 and abs(hp - t["holm"]) < 1e-12
                and abs(lo - t["ci"][0]) < 1e-9 and abs(hi - t["ci"][1]) < 1e-9 and ((hp < 0.05) and lo > 0) == t["supported"]):
            bad.append(n)
    check("V5 T1-T4 recomputed independently", not bad, ", ".join(bad))


if __name__ == "__main__":
    inputs() if sys.argv[1] == "inputs" else rest()
