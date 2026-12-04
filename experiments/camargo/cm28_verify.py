"""PREREGISTRATION_28 Part K verification.
K-V1 LIN-1 scores exactly the frames lf/base.json scored (frame counts per group and subject identical)
K-V2 frame-by-frame streaming (reset + step) equals the batch path on one confirmation subject (< 1e-9 rad)
K-V3 the features are [z, diff(z)] with the stored development statistics; the plane uses one rotation pair"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, f"{os.path.dirname(os.path.dirname(HERE))}/src")
import cm_lf_data as D
import cm28

LOG = []


def check(name, ok, detail=""):
    LOG.append(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"); print(LOG[-1], flush=True)


def main():
    res = json.load(open(f"{cm28.OUT}/lin1.json")); base = json.load(open(f"{HERE}/lf/base.json"))
    ao = base["AO_selected"]; bad = []
    for s in D.CONF:
        for g, v in res["est"][s]["R"].items():
            if v[2] != base["est"][ao][s]["R"][g][2] or v[2] != base["est"]["PP-vel"][s]["R"][g][2]:
                bad.append((s, g, v[2], base["est"][ao][s]["R"][g][2]))
    check("K-V1 identical scored frames to base.json (AO-hip and PP-vel)", not bad, str(bad[:3]))
    est = cm28.fit()
    tr = max(D.subject("AB15"), key=lambda t: len(t["theta"]))
    F = cm28.feats(tr); batch = est.phase_trial(F)
    est.reset(); stream = np.array([est.step(F[i]) for i in range(len(F))])
    d = float(np.max(np.abs(np.angle(np.exp(1j * (batch - stream))))))
    check("K-V2 streaming equals batch (longest AB15 trial)", d < 1e-9, f"max |diff| {d:.2e} rad over {len(F)} frames")
    z = (tr["theta"] - cm28.ST["mean"]) / cm28.ST["sd"]
    ok = np.allclose(F[:, 0], z) and np.allclose(F[1:, 1], np.diff(z)) and F[0, 1] == 0 and len(res["pair_scores"]) == 1
    check("K-V3 features [z, diff z] with stored statistics; one rotation pair", ok, f"pairs {res['pair_scores']}")
    open(f"{cm28.OUT}/verify.txt", "w").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
