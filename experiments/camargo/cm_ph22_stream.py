"""Batch 22: frame-by-frame streaming check and latency of the frozen estimator X (StreamingEncoder.step +
UnsupervisedPhaseEstimator.step) against the batch path used in the evaluation. Development subject AB06, split 1.
usage: python3 cm_ph22_stream.py -> ph22/stream_check.json"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, f"{REPO}/src")
import cm_lf_data as D
import cm_ph22_dev as DV
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator, wrap
from sit_fuse_rtrbm.temporal.streaming import StreamingEncoder


def main():
    import torch
    import cm_rep  # noqa
    import cm_split as S
    torch.set_num_threads(1)
    fr = json.load(open(f"{DV.OUT}/frozen.json"))
    seed = 1
    sp = S.get_split(seed, "P"); sc = sp["sc"]; ch = DV.channels(fr["input"])
    tr_subj = [S.SUBJECTS[i] for i in sp["tr_subj"]]
    m = torch.load(DV.model_path(fr["input"], "canon_wp1", seed), weights_only=False); m.eval()
    Xs, Xp = [], []
    for s in tr_subj[:2]:
        F = DV.subject_feats("RT", s, sc, ch, m)
        for i, tr in enumerate(D.subject(s)):
            c = DV.score_frames(tr, True)
            if len(c):
                Xs.append(F[i][c].astype(np.float64)); Xp.append(F[i][c - 1].astype(np.float64))
    est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0)).fit(np.concatenate(Xs), np.concatenate(Xp))
    est.sign, est.offset = 1, 0.3
    trs = [t for t in D.subject("AB06") if t["mode"] in ("stair", "levelground")][:6]
    enc = StreamingEncoder(m)
    mx, times = 0.0, []
    for tr in trs:
        Z = ((tr["P"] - sc.mean_) / sc.scale_).astype(np.float32)[:, ch]
        with torch.no_grad():
            Hb = m.forward(torch.as_tensor(Z[None])).numpy()[0].astype(np.float64)
        batch = est.phase_trial(Hb)
        enc.reset(); est.reset(); out = []
        for z in Z:
            t0 = time.perf_counter()
            h = enc.step(torch.as_tensor(z)).detach().numpy().astype(np.float64).ravel()
            out.append(est.step(h))
            times.append(time.perf_counter() - t0)
        mx = max(mx, float(np.max(np.abs(wrap(np.array(out) - batch)))))
    t = np.array(times) * 1e3
    res = {"max_abs_phase_diff_rad": mx, "frames": int(len(t)), "ms_mean": float(t.mean()), "ms_p99": float(np.percentile(t, 99)),
           "ms_max": float(t.max()), "note": "streaming step vs batch path; one thread; includes encoder + plane + PLL + calibration"}
    json.dump(res, open(f"{DV.OUT}/stream_check.json", "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
