"""PREREGISTRATION_31 verification -> k31/verify.txt
V1 windows: one position list for all encoders, cap <= 400 per subject and mode, delayed copies exact from the full trial
V2 models: 30 epochs, W'=0 and frozen for DE (learned for X), visible 14 / 42, no divergence
V3 scoring: every evaluation scores exactly the frames of lf/base.json (identical counts per group and subject)
V4 K1-K5 recomputed independently (own random sign flips, loop bootstrap, own Holm) from the raw evaluation files
V5 resume: DE0 seed 0 retrained with an interruption gives bit-identical parameters (run: python3 cm31_verify.py resume)"""
import collections
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cm_lf_data as D
import cm31

OUT = cm31.OUT


def check(name, ok, detail=""):
    line = f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"; print(line, flush=True)
    open(f"{OUT}/verify.txt", "a").write(line + "\n")


def v1():
    pos = cm31.window_positions()
    cnt = collections.Counter((s, D.subject(s)[i]["mode"]) for s, i, k in pos)
    ok = max(cnt.values()) <= 400
    W0, p0 = cm31.windows("X")
    for enc in ("DE0", "DE10", "DE20"):
        W, p = cm31.windows(enc); ok &= p == p0 and np.array_equal(W[:, :, :14], W0)
        for j in np.random.RandomState(7).choice(len(p), 60, replace=False):
            s, i, k = p[j]; P = D.subject(s)[i]["P"].astype(np.float32)
            for blk, lag in enumerate(cm31.LAGS[enc]):
                ok &= np.array_equal(W[j][:, blk * 14:(blk + 1) * 14], P[np.maximum(np.arange(k * 30, (k + 1) * 30) - lag, 0)])
    check("V1 windows: shared positions, cap, exact delayed copies", bool(ok), f"{len(pos)} windows, max per subject-mode {max(cnt.values())}")


def v2():
    import torch
    bad = []
    for enc in cm31.LAGS:
        if enc == "LIN":
            continue
        for s in (0, 1, 2):
            d = cm31.model_dir(enc, s); h = json.load(open(f"{d}/h.json")); done = json.load(open(f"{d}/done.json"))
            m = torch.load(f"{d}/m.pt", weights_only=False); wp = float(m.W_prime.detach().abs().max())
            ok = h["epoch"] == 30 and (14 if enc == "X" else 42) in tuple(m.W.shape) and not done.get("diverged")
            ok &= (wp > 0.5) if enc == "X" else (wp == 0.0)
            if not ok:
                bad.append(f"{enc}/s{s}")
    check("V2 models: 30 epochs, visible units, W' learned for X and zero for DE, no divergence", not bad, ", ".join(bad))


def v3():
    base = json.load(open(f"{HERE}/lf/base.json")); ao = base["AO_selected"]; bad = []
    files = [f for f in os.listdir(OUT) if f.startswith("eval_") and f.endswith(".json")]
    for f in files:
        e = json.load(open(f"{OUT}/{f}"))
        for s in D.CONF:
            for g, v in e["est"][s]["R"].items():
                if v[2] != base["est"][ao][s]["R"][g][2]:
                    bad.append((f, s, g))
    check("V3 every evaluation scores exactly the base.json frames", not bad and len(files) == 13, f"{len(files)} evaluation files; {bad[:2]}")


def v4():
    import cm31_report as Rp
    V = json.load(open(f"{OUT}/verdicts.json"))["K"]
    base = json.load(open(f"{HERE}/lf/base.json"))
    m = lambda enc: np.array([np.mean([json.load(open(f"{OUT}/eval_{enc}_s{sd}.json"))["est"][s]["R"]["ALL"][0] for sd in (0, 1, 2)]) for s in D.CONF])
    lin = np.array([json.load(open(f"{OUT}/eval_LIN.json"))["est"][s]["R"]["ALL"][0] for s in D.CONF])
    ao = np.array([base["est"]["AO_w4.0_a2.0"][s]["R"]["ALL"][0] for s in D.CONF])
    mine = [ao - m("DE10"), m("DE0") - m("DE10"), m("DE0") - m("X"), m("X") - m("DE10") + 0.5, lin - m("DE10")]
    ps = []
    for d in mine:
        rng = np.random.RandomState(1); sg = rng.choice([-1.0, 1.0], size=(100000, len(d)))
        ps.append((int(sum(abs(float(np.dot(r, d)) / len(d)) >= abs(d.mean()) - 1e-12 for r in sg)) + 1) / 100001)
    order = sorted(range(5), key=lambda i: ps[i]); hol = [0] * 5; prev = 0
    for r, i in enumerate(order):
        prev = max(prev, min(1.0, (5 - r) * ps[i])); hol[i] = prev
    bad = []
    for (n, t), d, p, h in zip(V.items(), mine, ps, hol):
        rng = np.random.RandomState(0); bm = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(10000)])
        lo, hi = np.percentile(bm, [2.5, 97.5])
        if not (np.allclose(d, t["per_subject"]) and abs(p - t["p"]) < 1e-12 and abs(h - t["holm"]) < 1e-12
                and abs(lo - t["ci"][0]) < 1e-9 and abs(hi - t["ci"][1]) < 1e-9 and ((h < 0.05) and lo > 0) == t["supported"]):
            bad.append(n)
    check("V4 K1-K5 recomputed independently", not bad, ", ".join(bad))


def resume():
    import torch
    tmp = tempfile.mkdtemp(); orig = cm31.model_dir
    cm31.model_dir = lambda enc, seed: f"{tmp}/{enc}_s{seed}"
    st = cm31.train("DE0", 0, time.time() + 90); mid = json.load(open(f"{tmp}/DE0_s0/h.json"))["epoch"]
    cm31.train("DE0", 0, time.time() + 1e9)
    a = torch.load(f"{tmp}/DE0_s0/m.pt", weights_only=False).state_dict(); b = torch.load(f"{orig('DE0', 0)}/m.pt", weights_only=False).state_dict()
    mx = max(float((a[k] - b[k]).abs().max()) for k in a)
    check(f"V5 interrupted at epoch {mid} and resumed = uninterrupted (DE0 seed 0)", st == "partial" and 0 < mid < 30 and mx == 0.0, f"max |param diff| {mx:.1e}")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    if sys.argv[1:] == ["resume"]:
        resume()
    else:
        v1(); v2(); v3(); v4()
