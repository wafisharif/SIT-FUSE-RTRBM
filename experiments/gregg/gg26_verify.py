"""Independent checks for PREREGISTRATION_25 Part F inputs and PREREGISTRATION_26 (harmonic plane selection)."""
import json
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["GG_INPUT"] = "SEG7"
import gg_data as G
import gg_run as GR

OK = []


def check(n, c, d=""):
    OK.append(bool(c)); print(("PASS " if c else "FAIL ") + n + (f"  [{d}]" if d else ""), flush=True)


def main():
    # 1. segment inclination formula, recomputed by hand for 5 frames of one trial (100 Hz, before resampling)
    f = h5py.File(G.MAT, "r"); mk = f["Streaming"]["AB04"]["Tread"]["i0"]["markers"]
    P = {k: mk[k][()].T for k in G._NEED}
    seg, miss = G.seg_inclinations(P)
    rows = [1000, 2000, 3000, 4000, 5000]; mx = 0
    for r in rows:
        a = (P["LASI"][r, :3] + P["RASI"][r, :3]) / 2; p = (P["LPSI"][r, :3] + P["RPSI"][r, :3]) / 2
        fw = (a - p) * np.array([1, 1, 0]); fw /= np.linalg.norm(fw)
        th = P["RKNE"][r, :3] - P["RGT"][r, :3]
        ang = np.degrees(np.arctan2(th @ fw, -th[2]))
        pp = np.degrees(np.arctan2((a - p)[2], (a - p) @ fw))
        mx = max(mx, abs(ang - seg[r, G.SEG_R_THIGH]), abs(pp - seg[r, 0]))
    check("SEG7 right-thigh and pelvis formulas match a hand computation", mx < 1e-9, f"max diff {mx:.1e}")
    # 2. harmonic selection re-done independently for fold 2 (choice of pair)
    import torch
    ev = json.load(open(f"{GR.OUT}/eval_SEG7_own_harmonic_f2.json"))
    trs, tes = GR.fold_subjects(2); sc, _ = GR.scaler(2)
    m = torch.load(f"{GR.MODELS}/canon_wp1_f2/m.pt", weights_only=False).eval()
    X, Xp, Z = [], [], []
    for s in trs:
        TRs = GR.subj(s); F = GR.feats("RT", TRs, sc, m)
        for i, t in enumerate(TRs):
            c = G.scored(t, "R", G.DECISION); X.append(F[i][c]); Xp.append(F[i][c - 1]); Z.append(((t["P"] - sc.mean_) / sc.scale_)[c])
    X, Xp, Z = [np.concatenate(v).astype(float) for v in (X, Xp, Z)]
    mu = X.mean(0); V = np.linalg.svd(X - mu, full_matrices=False)[2][:6].T
    Y, dY = (X - mu) @ V, (X - Xp) @ V
    # skew least squares via the normal equations on vec(M) (independent of fit_skew)
    pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    A = np.zeros((Y.size, len(pairs)))
    for k, (i, j) in enumerate(pairs):
        B = np.zeros((6, 6)); B[i, j], B[j, i] = 1, -1; A[:, k] = (Y @ B).ravel()
    cf = np.linalg.solve(A.T @ A, A.T @ dY.ravel()); M = np.zeros((6, 6))
    for c_, (i, j) in zip(cf, pairs):
        M[i, j], M[j, i] = c_, -c_
    w, vec = np.linalg.eig(M)
    sub = np.sort(np.random.RandomState(0).choice(len(X), 20000, replace=False))
    scores = []
    for i in [i for i in range(6) if w[i].imag > 1e-12]:
        u = vec[:, i].real / np.linalg.norm(vec[:, i].real); q = vec[:, i].imag; q = q - (q @ u) * u; q /= np.linalg.norm(q)
        zz = (X[sub] - mu) @ (V @ np.stack([u, q], 1)); ps = np.arctan2(zz[:, 1], zz[:, 0])
        H = np.stack([np.ones_like(ps), np.cos(ps), np.sin(ps), np.cos(2 * ps), np.sin(2 * ps)], 1)
        r2 = []
        for c in range(Z.shape[1]):
            beta = np.linalg.lstsq(H, Z[sub, c], rcond=None)[0]; r2.append(1 - np.var(Z[sub, c] - H @ beta) / np.var(Z[sub, c]))
        scores.append((w[i].imag, float(np.mean(r2))))
    st = ev["pair_scores"]["X"]
    a = sorted(scores); b = sorted([tuple(x) for x in st])
    check("harmonic pair scores reproduced independently (fold 2)", all(abs(x[0] - y[0]) < 1e-9 and abs(x[1] - y[1]) < 1e-6 for x, y in zip(a, b)), str([(round(x[0], 4), round(x[1], 3)) for x in a]))
    chosen = max(scores, key=lambda s: s[1])[0] * 60 / (2 * np.pi); dominant = max(scores, key=lambda s: s[0])[0] * 60 / (2 * np.pi)
    check("selected pair is the stride-rate pair, not the dominant step-rate pair", chosen < dominant, f"selected {chosen:.2f} Hz, dominant {dominant:.2f} Hz")
    print(f"{sum(OK)}/{len(OK)} checks passed")


if __name__ == "__main__":
    main()
