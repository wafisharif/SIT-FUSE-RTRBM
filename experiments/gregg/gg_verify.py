"""Independent checks for PREREGISTRATION_24. usage: python3 gg_verify.py"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
import gg_run as GR
import cm_lf_est as E

OK = []


def check(n, c, d=""):
    OK.append(bool(c)); print(("PASS " if c else "FAIL ") + n + (f"  [{d}]" if d else ""), flush=True)


def circ(p, y):
    return np.abs(np.angle(np.exp(1j * (p - 2 * np.pi * y / 100)))) / (2 * np.pi) * 100


def main():
    # 1. fold design: each subject tested once, never in its own training set
    tested = [s for f in range(1, 6) for s in GR.fold_subjects(f)[1]]
    check("each subject tested exactly once", sorted(tested) == G.SUBJ)
    check("no test subject in its fold's training set", all(not set(GR.fold_subjects(f)[1]) & set(GR.fold_subjects(f)[0]) for f in range(1, 6)))
    # 2. phase labels: right hip flexed near right heel strike in every subject's level treadmill trial
    ok = []
    for s in G.SUBJ:
        t = [x for x in G.subject(s) if x["trial"] == "Tread__i0"][0]
        ok.append(np.nanmean(t["theta"][t["phR"] < 3]) > np.nanmean(t["theta"][(t["phR"] > 45) & (t["phR"] < 55)]) + 15)
    check("heel-strike labels: right hip flexed at right HS in all 10 subjects", all(ok))
    # 3. independent recomputation of X for fold 3 (AB05, AB06): own jPCA, own PLL, brute-force calibration
    fold = 3; ev = json.load(open(f"{GR.OUT}/eval_f{fold}.json"))
    trs, tes = GR.fold_subjects(fold); sc, _ = GR.scaler(fold)
    m = torch.load(f"{GR.OUT}/models/canon_wp1_f{fold}/m.pt", weights_only=False).eval()

    def hid(t):
        with torch.no_grad():
            return m.forward(torch.as_tensor(((t["P"] - sc.mean_) / sc.scale_).astype(np.float32)[None])).numpy()[0].astype(np.float64)
    X, Xp = [], []
    for s in trs:
        for t in G.subject(s):
            c = G.scored(t, "R", G.DECISION)
            if len(c):
                h = hid(t); X.append(h[c]); Xp.append(h[c - 1])
    X, Xp = np.concatenate(X), np.concatenate(Xp); mu = X.mean(0)
    V = np.linalg.svd(X - mu, full_matrices=False)[2][:6].T; Y, dY = (X - mu) @ V, (X - Xp) @ V
    pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    A = np.stack([(Y @ (lambda B: (B.__setitem__((i, j), 1), B.__setitem__((j, i), -1), B)[2])(np.zeros((6, 6)))).ravel() for i, j in pairs], 1)
    cf = np.linalg.solve(A.T @ A, A.T @ dY.ravel()); M = np.zeros((6, 6))
    for c_, (i, j) in zip(cf, pairs):
        M[i, j], M[j, i] = c_, -c_
    w, vec = np.linalg.eig(M); k = int(np.argmax(np.abs(w.imag)))
    u = vec[:, k].real / np.linalg.norm(vec[:, k].real); q = vec[:, k].imag; q = q - (q @ u) * u; q /= np.linalg.norm(q)
    B = V @ np.stack([u, q], 1)
    psi = lambda h: np.arctan2(((h - mu) @ B)[:, 1], ((h - mu) @ B)[:, 0])
    dirn = 1 if np.angle(np.exp(1j * (psi(X) - psi(Xp)))).mean() >= 0 else -1

    def pll(p):
        dt = 1 / 60; k1, k2 = 2 * 0.707 * 2 * dt, (2 * dt) ** 2; o = np.empty(len(p)); ph, om = p[0] % (2 * np.pi), 2 * np.pi / 1.1; o[0] = ph
        for t in range(1, len(p)):
            pr = ph + om * dt; e = np.angle(np.exp(1j * (p[t] - pr))); ph = (pr + k1 * e) % (2 * np.pi)
            om = min(max(om + k2 * e / dt, 2 * np.pi * .3), 2 * np.pi * 3); o[t] = ph
        return o

    def tracked(s, groups):
        P_, Y_, G_ = [], [], []
        for t in G.subject(s):
            c = G.scored(t, "R", groups)
            if len(c):
                pp = pll(np.mod(dirn * psi(hid(t)), 2 * np.pi)); P_.append(pp[c]); Y_.append(t["phR"][c]); G_.append(t["grp"][c])
        return np.concatenate(P_), np.concatenate(Y_), np.concatenate(G_)
    tp = [tracked(s, G.DECISION) for s in trs]
    P, Yt = np.concatenate([x[0] for x in tp]), np.concatenate([x[1] for x in tp])
    _, sg, dd = min(((np.mean(circ(s_ * P[::4] + d_, Yt[::4])), s_, d_) for s_ in (1, -1) for d_ in np.arange(0, 2 * np.pi, np.pi / 1800)))
    for s in tes:
        p, y, g = tracked(s, None); e = circ(sg * p + dd, y); st = ev["est"]["X"][s]["R"]
        for grp in ("LG", "SD", "TR"):
            gi = G.GROUPS.index(grp)
            check(f"X fold 3 {s} {grp}: independent {e[g == gi].mean():.3f} vs stored {st[grp][0]:.3f}", abs(e[g == gi].mean() - st[grp][0]) < 0.05 and (g == gi).sum() == st[grp][2])
        dm = np.isin(g, G.DECISION)
        check(f"X fold 3 {s} overall", abs(e[dm].mean() - st["ALL"][0]) < 0.05, f"{e[dm].mean():.3f} vs {st['ALL'][0]:.3f}")
    # 4. AO-hip recomputed for fold 3 test subjects with the stored calibration
    allP = np.concatenate([t["P"] for s in trs for t in G.subject(s)]).astype(np.float64); mu2, sd2 = allP.mean(0), allP.std(0)
    sgA, dlA = ev["est"]["AO-hip"]["_cal"]
    for s in tes:
        es, gs = [], []
        for t in G.subject(s):
            c = G.scored(t, "R", None)
            if len(c):
                a = E.ao((t["P"][:, G.HIP_R] - mu2[G.HIP_R]) / sd2[G.HIP_R], 4.0, 2.0)[0]
                es.append(circ(sgA * a[c] + dlA, t["phR"][c])); gs.append(t["grp"][c])
        es, gs = np.concatenate(es), np.concatenate(gs); dm = np.isin(gs, G.DECISION)
        check(f"AO-hip fold 3 {s} overall recomputed", abs(es[dm].mean() - ev["est"]["AO-hip"][s]["R"]["ALL"][0]) < 1e-6)
    print(f"{sum(OK)}/{len(OK)} checks passed")


if __name__ == "__main__":
    main()
