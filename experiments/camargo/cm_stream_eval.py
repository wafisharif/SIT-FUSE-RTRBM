"""Batch 13 (PREREGISTRATION_13): streaming gait-phase estimation with frozen models.
usage: python3 cm_stream_eval.py budget_s   -> stream_eval/s{seed}.json (resumable per split seed)"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_h21 as H
import cm_rep as P
import cm_stream as ST
from sit_fuse_rtrbm.temporal.streaming import (RidgeReadout, StreamingEncoder, StreamingPhaseEstimator,
                                               circular_error, phase_to_unit_circle)
from sklearn.metrics import r2_score

OUT = f"{P.HERE}/stream_eval"
BINS = {"all": (60, 10 ** 9), "b60": (60, 300), "b300": (300, 600), "b600": (600, 10 ** 9)}
COLD_BINS = {"c2": (2, 30), "c30": (30, 60), "c60": (60, 150)}
RUN_MIN = 150
ESTS = ["rt_stream", "w0_stream", "rt_reset", "frame", "framediff"]
STEP = 5
BURN = 2


def r2sc(pred_sc, true_pct):
    y = phase_to_unit_circle(true_pct)
    return float(np.mean([r2_score(y[:, j], pred_sc[:, j]) for j in range(2)]))


def train_windows(F):
    """steady training-subject windows (every 2nd, as H21) and per-frame phase for them."""
    df = F.sp["df"]
    _, ok = H.phase_table(df)
    steady = df.steady.values & ~df.trans.values & ok
    tr = np.where(steady & df.subj_i.isin(F.sp["tr_subj"]).values)[0][::2]
    ph = np.full((len(tr), ST.T), np.nan, np.float32)
    for r, i in enumerate(tr):
        s, tn, k = df.subject.values[i], df.trial.values[i], df.k.values[i]
        raw = {x["trial"]: x for x in ST.load_raw(s)}[tn]
        ph[r] = raw["ph"][k * ST.T:(k + 1) * ST.T]
    return F.Z[tr], ph


def frame_feats(Z, kind):
    """features of a [N, T, nv] block for the memoryless baselines at frames 1..T-1 (flattened)."""
    cur = Z[:, 1:]
    if kind == "frame":
        return cur.reshape(-1, cur.shape[2])
    return np.concatenate([cur, Z[:, 1:] - Z[:, :-1]], axis=2).reshape(-1, 2 * cur.shape[2])


def stream_feats(Z, kind):
    if kind == "frame":
        return Z
    d = np.zeros_like(Z)
    d[1:] = Z[1:] - Z[:-1]
    return np.concatenate([Z, d], axis=1)


def evaluate(F, est, readouts, strs, with_reset):
    """per-estimator predictions on frames t % STEP == 0, ok and finite phase, grouped by bin."""
    pick = []
    for s in strs:
        t = np.arange(len(s["Z"]))
        pick.append(t[s["ok"] & np.isfinite(s["ph"]) & (t % STEP == 0) & (t >= BURN)])
    si = np.concatenate([np.full(len(p), i) for i, p in enumerate(pick)])
    ti = np.concatenate(pick)
    truth = np.concatenate([s["ph"][p] for s, p in zip(strs, pick)])
    pred = {}
    pred["rt_stream"] = est["canon_wp1"].readout.predict(
        np.concatenate(ST.padded_hidden(F.rbm("canon_wp1"), strs, pick=pick)))
    pred["w0_stream"] = est["w0"].readout.predict(np.concatenate(ST.padded_hidden(F.rbm("w0"), strs, pick=pick)))
    for k in ("frame", "framediff"):
        pred[k] = readouts[k].predict(np.concatenate([stream_feats(s["Z"], k)[p] for s, p in zip(strs, pick)]))
    if with_reset:
        m = F.rbm("canon_wp1")
        idx = np.where(ti >= ST.T - 1)[0]
        pred_reset = np.full((len(ti), 2), np.nan)
        for c in range(0, len(idx), 4096):
            ch = idx[c:c + 4096]
            x = np.stack([strs[si[j]]["Z"][ti[j] - ST.T + 1:ti[j] + 1] for j in ch])
            with torch.no_grad():
                h = m.forward(torch.as_tensor(x))[:, -1].numpy()
            pred_reset[ch] = est["canon_wp1"].readout.predict(h)
        pred["rt_reset"] = pred_reset
    res = {}
    for name, p in pred.items():
        res[name] = {}
        for b, (lo, hi) in BINS.items():
            m = (ti >= lo) & (ti < hi) & np.isfinite(p).all(1)
            if m.sum() < 50:
                res[name][b] = None
                continue
            pct, _ = est["canon_wp1"].decode_sc(p[m])
            res[name][b] = dict(r2=r2sc(p[m], truth[m]), med_err=float(np.median(circular_error(pct, truth[m]))),
                                n=int(m.sum()))
    return res


def ok_runs(ok, ph):
    """(start, end) of maximal runs of scorable frames (ok) of length >= RUN_MIN."""
    d = np.diff(np.r_[0, ok.astype(np.int8), 0])
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(a, b) for a, b in zip(st, en) if b - a >= RUN_MIN]


def coldstart(F, est, strs):
    """restart from h0 at the start of each long scorable run; compare to the carried state on identical frames."""
    runs = [(i, a, a + RUN_MIN) for i, s in enumerate(strs) for a, b in ok_runs(s["ok"], s["ph"])]
    if not runs:
        return None
    m = F.rbm("canon_wp1")
    x = np.stack([strs[i]["Z"][a:b] for i, a, b in runs])
    with torch.no_grad():
        hc = m.forward(torch.as_tensor(x)).numpy()
    rel = np.arange(RUN_MIN)
    sel_rel = rel[(rel >= BURN) & (rel % STEP == 0)]
    pick = [np.array([], dtype=int) for _ in strs]
    for i, a, b in runs:
        pick[i] = np.union1d(pick[i], a + sel_rel).astype(int)
    carried = ST.padded_hidden(m, strs, pick=pick)
    cold_p, carr_p, truth, relf = [], [], [], []
    for j, (i, a, b) in enumerate(runs):
        ph = strs[i]["ph"][a + sel_rel]
        okk = np.isfinite(ph)
        if not okk.any():
            continue
        pos = np.searchsorted(pick[i], a + sel_rel[okk])
        cold_p.append(est["canon_wp1"].readout.predict(hc[j][sel_rel[okk]]))
        carr_p.append(est["canon_wp1"].readout.predict(carried[i][pos]))
        truth.append(ph[okk])
        relf.append(sel_rel[okk])
    cp, ap, y, r = map(np.concatenate, (cold_p, carr_p, truth, relf))
    res = {"n_runs": len(runs)}
    for b, (lo, hi) in COLD_BINS.items():
        mm = (r >= lo) & (r < hi)
        if mm.sum() < 50:
            res[b] = None
            continue
        res[b] = dict(cold=r2sc(cp[mm], y[mm]), carried=r2sc(ap[mm], y[mm]), n=int(mm.sum()))
    return res


def decode_sc(self, sc):
    from sit_fuse_rtrbm.temporal.streaming import unit_circle_to_phase
    return unit_circle_to_phase(sc), np.hypot(sc[:, 0], sc[:, 1])


StreamingPhaseEstimator.decode_sc = decode_sc


def one(seed):
    F = P.Frozen("P", "all", seed)
    W, ph = train_windows(F)
    est = {}
    for m in ("canon_wp1", "w0"):
        est[m] = StreamingPhaseEstimator(StreamingEncoder(F.rbm(m)), alpha=1.0).fit(W, ph, burn_in=BURN)
    readouts = {}
    for k in ("frame", "framediff"):
        X = frame_feats(W, k)
        okk = np.isfinite(ph[:, 1:].reshape(-1))
        # frames 0 and 1 excluded on both sides for comparability with burn_in=2
        keep = np.ones(ph.shape, bool)
        keep[:, :BURN] = False
        keep = keep[:, 1:].reshape(-1) & okk
        y = phase_to_unit_circle(np.where(okk, ph[:, 1:].reshape(-1), 0.0))
        readouts[k] = RidgeReadout(1.0).fit(X[keep], y[keep])
    out = {"seed": seed, "n_train_windows": int(len(W))}
    # S1: streaming == forward on real streams
    new_s = ST.streams(ST.D.NEW, F.sc, ST.new_df())
    enc = StreamingEncoder(F.rbm("canon_wp1"))
    out["s1_max_diff"] = float(max(enc.max_abs_difference(s["Z"][None]) for s in new_s[::max(1, len(new_s) // 6)][:6]))
    out["new"] = evaluate(F, est, readouts, new_s, True)
    orig_s = ST.streams([f"AB{6 + i:02d}" for i in range(9) if i in F.sp["te_subj"]], F.sc, ST.orig_df())
    out["orig"] = evaluate(F, est, readouts, orig_s, True)
    out["cold_new"] = coldstart(F, est, new_s)
    out["cold_orig"] = coldstart(F, est, orig_s)
    # sensitivity: readout trained on whole training-subject streams (canon_wp1)
    tr_names = [f"AB{6 + i:02d}" for i in F.sp["tr_subj"]]
    trs = ST.streams(tr_names, F.sc, ST.orig_df())
    H_ = ST.padded_hidden(F.rbm("canon_wp1"), trs)
    X, Y = [], []
    for s, h in zip(trs, H_):
        m = s["ok"] & np.isfinite(s["ph"])
        m[:BURN] = False
        X.append(h[m])
        Y.append(phase_to_unit_circle(s["ph"][m]))
    ro = RidgeReadout(1.0).fit(np.concatenate(X), np.concatenate(Y))
    e2 = StreamingPhaseEstimator(StreamingEncoder(F.rbm("canon_wp1")), alpha=1.0)
    e2.readout = ro
    out["new_streamtrained"] = evaluate_single(F, e2, new_s)
    return out


def evaluate_single(F, e, strs):
    pick = []
    for s in strs:
        t = np.arange(len(s["Z"]))
        pick.append(t[s["ok"] & np.isfinite(s["ph"]) & (t % STEP == 0) & (t >= BURN)])
    hid = ST.padded_hidden(F.rbm("canon_wp1"), strs, pick=pick)
    p = e.readout.predict(np.concatenate(hid))
    y = np.concatenate([s["ph"][q] for s, q in zip(strs, pick)])
    t = np.concatenate(pick)
    res = {}
    for b, (lo, hi) in BINS.items():
        m = (t >= lo) & (t < hi)
        if m.sum() < 50:
            res[b] = dict(r2=None, med_err=None, n=int(m.sum()))
            continue
        pct, _ = e.decode_sc(p[m])
        res[b] = dict(r2=r2sc(p[m], y[m]), med_err=float(np.median(circular_error(pct, y[m]))), n=int(m.sum()))
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t0, budget = time.time(), float(sys.argv[1])
    for seed in range(1, 11):
        f = f"{OUT}/s{seed}.json"
        if os.path.exists(f) and "all" in json.load(open(f))["new"]["rt_stream"]:
            continue
        if time.time() - t0 > budget:
            print("budget")
            break
        json.dump(one(seed), open(f, "w"))
        print("seed", seed, round(time.time() - t0), "s", flush=True)
