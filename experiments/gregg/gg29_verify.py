"""PREREGISTRATION_29 verification -> gg/p29_verify.txt
V1 windows: base input at the batch 24/27/28 positions, DE columns are the exact lagged copies (all folds)
   usage: GG_INPUT=G12 python3 gg29_verify.py windows ; GG_INPUT=SEG7 python3 gg29_verify.py windows
V2 the X and X-w0 rows reproduce the stored batch 24/27/28 evaluations (<= 0.01 points, identical frame counts)
V3 models: W0T 150 epochs, lr 0.03, W'=0, c visible; DE 30 epochs, lr 0.3, W'=0, 3c visible; no divergence
V4 per-frame files reproduce the JSON summaries
V5 F1-F5 recomputed independently from the raw JSON/npz files
   usage: python3 gg29_verify.py rest"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = f"{HERE}/gg"
NCH = {"J12": 12, "J2": 2, "C2": 2, "C1v": 2, "J1v": 2}


def check(name, ok, detail=""):
    line = f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"; print(line, flush=True)
    open(f"{OUT}/p29_verify.txt", "a").write(line + "\n")


def windows():
    import gg29
    import gg_run as GR
    ok = True
    for lv in gg29.LEVELS:
        kind, arg, _ = gg29.LEVELS[lv]
        for f in range(1, 6):
            W, pos = gg29.train_windows(lv, "W0T", f); D, pos2 = gg29.train_windows(lv, "DE", f)
            ok &= pos == pos2
            if kind == "cols":
                ok &= np.array_equal(W, GR.scaler(f)[1][:, :, arg])
            else:
                import gg28
                ok &= np.array_equal(W[:, :, 0], GR.scaler(f)[1][:, :, arg])
            trs, _ = GR.fold_subjects(f)
            raw = {s: GR.subj(s) for s in trs}
            for j in np.random.RandomState(f).choice(len(pos), 50, replace=False):      # lagged copies from the full trial
                s, i, k = pos[j]; b = gg29.base(raw[s][i]["P"], lv)
                for L, blk in zip((0, 5, 10), range(3)):
                    src = b[np.maximum(np.arange(k * 30, (k + 1) * 30) - L, 0)]
                    ok &= np.array_equal(D[j][:, blk * NCH[lv]:(blk + 1) * NCH[lv]], src)
    check(f"V1 windows and lags ({os.environ.get('GG_INPUT')})", bool(ok))


def rest():
    import torch
    import gg_data as G
    # V2
    ref = {"J12": ("eval_harmonic_f{}.json", "R"), "J2": ("p27_J2_S0_f{}.json", "R"), "C2": ("p27_C2_S0_f{}.json", "R"),
           "C1v": ("p28_C1v_f{}.json", "R"), "J1v": ("p28_J1v_f{}.json", "R")}
    mx = 0.0
    for lv, (fn, key) in ref.items():
        for f in range(1, 6):
            a = json.load(open(f"{OUT}/p29_{lv}_f{f}.json")); b = json.load(open(f"{OUT}/{fn.format(f)}"))
            for lab in ("X", "X-w0"):
                for s in a["test"]:
                    for g, v in a["est"][lab][s]["R"].items():
                        w = b["est"][lab][s][key][g]
                        assert v[2] == w[2], (lv, f, lab, s, g)
                        if v[0] is not None:
                            mx = max(mx, abs(v[0] - w[0]))
    check("V2 X and X-w0 reproduce batches 24/27/28", mx <= 0.01, f"max |diff| {mx:.5f}; frame counts identical")
    # V3
    bad = []
    for lv in NCH:
        for f in range(1, 6):
            for ctrl, ep, lr, nv in (("W0T", 150, 0.03, NCH[lv]), ("DE", 30, 0.3, 3 * NCH[lv])):
                d = f"{OUT}/models_29/{lv}/{ctrl}_f{f}"; h = json.load(open(f"{d}/h.json")); done = json.load(open(f"{d}/done.json"))
                m = torch.load(f"{d}/m.pt", weights_only=False)
                ok = h["epoch"] == ep and abs(h["recipe"]["lr"] - lr) < 1e-12 and abs(m.optimizer.param_groups[0]["lr"] - lr) < 1e-12 \
                    and nv in tuple(m.W.shape) and float(m.W_prime.detach().abs().max()) == 0.0 and not done.get("diverged")
                if not ok:
                    bad.append(f"{lv}/{ctrl}/f{f}")
    check("V3 controls: epochs, learning rate, visible units, W'=0, no divergence", not bad, ", ".join(bad))
    # V4
    mx = 0.0
    for lv in NCH:
        for f in range(1, 6):
            e = json.load(open(f"{OUT}/p29_{lv}_f{f}.json")); z = np.load(f"{OUT}/p29_{lv}_f{f}.npz")
            for s in e["test"]:
                dec = np.isin(z[f"{s}|grp"], G.DECISION)
                for lab in e["est"]:
                    mx = max(mx, abs(float(z[f"{lab}|{s}|err"][dec].astype(np.float64).mean()) - e["est"][lab][s]["R"]["ALL"][0]))
    check("V4 per-frame files reproduce JSON", mx < 1e-4, f"max |diff| {mx:.2e}")
    # V5: independent recomputation (pandas pivot, polyfit slopes, bit-enumerated sign flips, loop bootstrap, own Holm)
    import pandas as pd
    rows = []
    for lv in NCH:
        for f in range(1, 6):
            e = json.load(open(f"{OUT}/p29_{lv}_f{f}.json"))
            for lab in e["est"]:
                for s in e["test"]:
                    rows.append(dict(level=lv, est=lab, subj=s, err=e["est"][lab][s]["R"]["ALL"][0]))
    df = pd.DataFrame(rows).pivot_table(index=["level", "subj"], columns="est", values="err")
    d = lambda lv, lab: (df.loc[lv][lab] - df.loc[lv]["X"]).reindex(G.SUBJ).values
    A = json.load(open(f"{OUT}/p29_ladderA.json"))
    DA = np.array([[A[s]["W0T"][j] - A[s]["X"][j] for j in range(3)] for s in G.SUBJ])
    mine = [d("J12", "W0T"), d("J12", "DE"), np.polyfit(np.arange(3), DA.T, 1)[0],
            np.mean([d(lv, "DE") for lv in ("J2", "C2", "C1v", "J1v")], 0), np.mean([d(lv, "W0T") for lv in ("J2", "C2")], 0)]
    V = json.load(open(f"{OUT}/p29_verdicts.json"))["F"]
    ps = []
    for x in mine:
        hit = sum(abs(np.mean(np.array([1 if (k >> j) & 1 else -1 for j in range(10)]) * x)) >= abs(x.mean()) - 1e-12 for k in range(1024))
        ps.append(hit / 1024)
    order = sorted(range(5), key=lambda i: ps[i]); holm = [0] * 5; prev = 0
    for r, i in enumerate(order):
        prev = max(prev, min(1.0, (5 - r) * ps[i])); holm[i] = prev
    bad = []
    for (n, t), x, p, hp in zip(V.items(), mine, ps, holm):
        rng = np.random.RandomState(0); bm = np.array([x[rng.randint(0, 10, 10)].mean() for _ in range(10000)])
        lo, hi = np.percentile(bm, [2.5, 97.5])
        if not (np.allclose(x, t["per_subject"]) and abs(p - t["p"]) < 1e-12 and abs(hp - t["holm"]) < 1e-12
                and abs(lo - t["ci"][0]) < 1e-9 and abs(hi - t["ci"][1]) < 1e-9 and ((hp < 0.05) and lo > 0) == t["supported"]):
            bad.append(n)
    check("V5 F1-F5 recomputed independently", not bad, ", ".join(bad))


if __name__ == "__main__":
    windows() if sys.argv[1] == "windows" else rest()
