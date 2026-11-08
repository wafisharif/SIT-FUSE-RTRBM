"""Batch 14 (PREREGISTRATION_14): calibrated free-energy novelty monitor with frozen 'lt' models.
usage: python3 cm_novelty_eval.py budget_s  -> novelty_eval/s{seed}.json (resumable)"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_analyze as A
import cm_rep as P
import cm_rep_data as D
import cm_stream as ST
from sit_fuse_rtrbm.temporal.novelty import NoveltyMonitor, StreamingNoveltyScorer, window_free_energy

OUT = f"{P.HERE}/novelty_eval"
METHODS = {"fe": "canon:fe", "mahal_frame": "ctrl:mahal_frame", "ar5": "ctrl:ar5", "pca_win": "pca_win", "gru_ae": "gru_ae"}
T = ST.T


def rates(score, thr, fam, nov, mode, sel_extra=None):
    out = dict(fpr=float((score[fam] > thr).mean()), tpr=float((score[nov] > thr).mean()),
               auroc=A.auroc(score[fam], score[nov]),
               tpr_ramp=float((score[nov & (mode == 2)] > thr).mean()), tpr_stair=float((score[nov & (mode == 3)] > thr).mean()))
    return out


def window_level(F, W, df, calib_scores, quant=0.95):
    mode, st = df["mode"].values, df.steady.values
    fam, nov = st & (mode <= 1), st & (mode >= 2)
    res = {}
    for k, kind in METHODS.items():
        sc = F.score(kind, W)
        thr = float(np.quantile(calib_scores[k], quant))
        res[k] = rates(sc, thr, fam, nov, mode)
        if k == "fe":
            res[k]["fpr_by_subject"] = {s: float((sc[fam & (df.subject.values == s)] > thr).mean()) for s in sorted(set(df.subject.values[fam]))}
            res[k]["fpr_q"] = {str(q): float((sc[fam] > float(np.quantile(calib_scores[k], q))).mean()) for q in (0.9, 0.95, 0.99)}
    return res


def frame_energy_moving_average(model, strs, window=T, batch=64):
    """moving-average free energy (state carried) at every frame via the same maths as StreamingNoveltyScorer."""
    out = [None] * len(strs)
    order = np.argsort([len(s["Z"]) for s in strs])
    for b in range(0, len(order), batch):
        ids = order[b:b + batch]
        L = max(len(strs[i]["Z"]) for i in ids)
        x = np.zeros((len(ids), L, strs[ids[0]]["Z"].shape[1]), np.float32)
        for j, i in enumerate(ids):
            x[j, :len(strs[i]["Z"])] = strs[i]["Z"]
        xt = torch.as_tensor(x)
        en = np.zeros((len(ids), L), np.float32)
        with torch.no_grad():
            h = model.h0.unsqueeze(0).expand(len(ids), -1)
            for t in range(L):
                en[:, t] = model.energy(xt[:, t], h).numpy()
                h, _ = model.hidden_sampling(xt[:, t], h)
        cs = np.cumsum(np.concatenate([np.zeros((len(ids), 1), np.float64), en], 1), axis=1)
        for j, i in enumerate(ids):
            n = len(strs[i]["Z"])
            t = np.arange(n)
            lo = np.maximum(0, t + 1 - window)
            out[i] = ((cs[j, t + 1] - cs[j, lo]) / (t + 1 - lo)).astype(np.float32)
    return out


def block_table(strs, ma):
    """one row per ok block: stream idx, trial mode, block k, moving-average score at the block's last frame, window score from h0."""
    rows = []
    for i, (s, m) in enumerate(zip(strs, ma)):
        n = len(s["Z"])
        for k in range(n // T):
            if s["ok"][k * T:(k + 1) * T].all():
                rows.append((i, s["mode"], k, m[(k + 1) * T - 1]))
    return rows


def streaming_level(F, strs_cal, strs_test, model):
    ma_c = frame_energy_moving_average(model, strs_cal)
    rc = block_table(strs_cal, ma_c)
    cal = np.array([r[3] for r in rc if r[1] <= 1 and r[2] >= 1])  # blocks ending at frame >= 59
    thr = float(np.quantile(cal, 0.95))
    ma_t = frame_energy_moving_average(model, strs_test)
    rt = block_table(strs_test, ma_t)
    idx, mode, k, sc = (np.array([r[j] for r in rt]) for j in range(4))
    # window (reset at block start) score of the same blocks, via the library function
    W = np.stack([strs_test[i]["Z"][kk * T:(kk + 1) * T] for i, kk in zip(idx, k)])
    wsc = window_free_energy(model, W)
    fam, nov = mode <= 1, mode >= 2
    res = dict(thr=thr, n_cal=int(len(cal)), n_fam=int(fam.sum()), n_nov=int(nov.sum()),
               alarm_fam=float((sc[fam & (k >= 1)] > thr).mean()), alarm_nov=float((sc[nov & (k >= 1)] > thr).mean()),
               auroc_stream=A.auroc(sc[fam & (k >= 1)], sc[nov & (k >= 1)]), auroc_window=A.auroc(wsc[fam & (k >= 1)], wsc[nov & (k >= 1)]),
               corr_stream_window=float(np.corrcoef(sc[k >= 1], wsc[k >= 1])[0, 1]))
    # N5 per-trial
    flag = (sc > thr) & (k >= 1)
    tr_nov, tr_fam, fam_min = [], [], 0.0
    for i in np.unique(idx):
        m = idx == i
        md = strs_test[i]["mode"]
        if md >= 2:
            tr_nov.append(bool(flag[m].any()))
        else:
            tr_fam.append(bool(flag[m].any()))
    nfam_blocks = int((fam & (k >= 1)).sum())
    res["trial_detect_novel"] = float(np.mean(tr_nov)) if tr_nov else None
    res["trial_false_alarm_familiar"] = float(np.mean(tr_fam)) if tr_fam else None
    res["n_trials_nov"], res["n_trials_fam"] = len(tr_nov), len(tr_fam)
    res["false_alarms_per_min_familiar"] = float(flag[fam].sum() / (nfam_blocks * T / 60.0 / 60.0)) if nfam_blocks else None
    return res


def one(seed):
    F = P.Frozen("P", "lt", seed)
    df, Z = F.sp["df"], F.Z
    mode, st = df["mode"].values, df.steady.values
    va = df.subj_i.isin(F.sp["va_subj"]).values
    te = df.subj_i.isin(F.sp["te_subj"]).values
    cal_idx = np.where(va & st & (mode <= 1))[0]
    calib = {k: F.score(kind, Z[cal_idx]) for k, kind in METHODS.items()}
    out = {"seed": seed, "n_cal": int(len(cal_idx))}
    # library vs reference implementation of the same score
    mon = NoveltyMonitor(F.rbm("canon"), quantile=0.95)
    out["monitor_vs_reference_max_diff"] = float(np.abs(mon.score(Z[cal_idx[:500]]) - calib["fe"][:500]).max())
    thr = mon.calibrate(Z[cal_idx])
    out["monitor_threshold"] = thr
    out["orig"] = window_level(F, Z[te], df[te].reset_index(drop=True), calib)
    dfn, Wn = D.new_windows("P", F.sc)
    out["new"] = window_level(F, Wn, dfn, calib)
    # streaming
    names = lambda ids: [f"AB{6 + i:02d}" for i in ids]
    cal_strs = [s for s in ST.streams(names(F.sp["va_subj"]), F.sc, ST.orig_df()) if s["mode"] <= 1]
    out["stream_orig"] = streaming_level(F, cal_strs, ST.streams(names(F.sp["te_subj"]), F.sc, ST.orig_df()), F.rbm("canon"))
    new_strs = ST.streams(ST.D.NEW, F.sc, ST.new_df())
    out["stream_new"] = streaming_level(F, cal_strs, new_strs, F.rbm("canon"))
    if seed == 1:  # real-model check: scorer loop == batched moving average
        sc = StreamingNoveltyScorer(F.rbm("canon"), window=T)
        x = new_strs[0]["Z"]
        sc.reset(1)
        loop = np.array([float(sc.step(x[t])[0][0]) for t in range(300)])
        out["scorer_vs_batch_max_diff"] = float(np.abs(loop - frame_energy_moving_average(F.rbm("canon"), [new_strs[0]])[0][:300]).max())
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t0, budget = time.time(), float(sys.argv[1])
    for seed in range(1, 11):
        f = f"{OUT}/s{seed}.json"
        if os.path.exists(f):
            continue
        if time.time() - t0 > budget:
            print("budget")
            break
        json.dump(one(seed), open(f, "w"))
        print("seed", seed, round(time.time() - t0), "s", flush=True)
