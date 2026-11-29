"""Diagnostic (not pre-registered): cycles of the label-free raw phase per labelled stride, on every test participant's
Tread__i0 trial, for X on G12 and on SEG7. A ratio near 1 means the plane rotates once per stride; near 2 means once
per step (left/right symmetry). Also lists the rotation frequencies of all jPCA eigen-pairs. -> gg/p25_freq.json"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = r'''
import json, numpy as np, torch, sys
import gg_run as GR, gg_data as G
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator, PlaneProjector, fit_skew
out = {}
for fold in range(1, 6):
    trs, tes = GR.fold_subjects(fold); sc, _ = GR.scaler(fold)
    m = torch.load(GR.MODELS + f"/canon_wp1_f{fold}/m.pt", weights_only=False).eval()
    Xs, Xp = [], []
    for s in trs:
        TRs = GR.subj(s); F = GR.feats("RT", TRs, sc, m)
        for i, t in enumerate(TRs):
            c = G.scored(t, "R", G.DECISION); Xs.append(F[i][c]); Xp.append(F[i][c - 1])
    Xs, Xp = np.concatenate(Xs).astype(float), np.concatenate(Xp).astype(float)
    est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0)).fit(Xs, Xp)
    mu = Xs.mean(0); V = np.linalg.svd(Xs - mu, full_matrices=False)[2][:6].T
    M = fit_skew((Xs - mu) @ V, (Xs - Xp) @ V); ev = np.linalg.eigvals(M)
    freqs = sorted({round(abs(float(x.imag)) * 60 / (2 * np.pi), 3) for x in ev if abs(x.imag) > 1e-9}, reverse=True)
    for s in tes:
        t = [x for x in GR.subj(s) if x["trial"] == "Tread__i0"][0]
        psi, _ = est.raw_phase(GR.feats("RT", [t], sc, m)[0].astype(float)); ok = np.isfinite(t["phR"])
        r = (np.unwrap(psi[ok])[-1] - np.unwrap(psi[ok])[0]) / (np.unwrap(2 * np.pi * t["phR"][ok] / 100)[-1] - np.unwrap(2 * np.pi * t["phR"][ok] / 100)[0])
        out[s] = {"ratio": float(r), "jpca_pair_freqs_hz": freqs}
print(json.dumps(out))
'''


def main():
    res = {}
    for inp in ("G12", "SEG7"):
        env = dict(os.environ, GG_INPUT=inp)
        p = subprocess.run([sys.executable, "-c", CODE], cwd=HERE, env=env, capture_output=True, text=True, timeout=580)
        res[inp] = json.loads(p.stdout.strip().splitlines()[-1])
    json.dump(res, open(f"{HERE}/gg/p25_freq.json", "w"), indent=1)
    for inp, d in res.items():
        print(inp, "ratio per test participant:", {s: round(v["ratio"], 2) for s, v in d.items()})
        print("   jPCA pair frequencies (Hz), first test participant of each fold:", [d[s]["jpca_pair_freqs_hz"] for s in ("AB01", "AB03", "AB05", "AB07", "AB09")])


if __name__ == "__main__":
    main()
