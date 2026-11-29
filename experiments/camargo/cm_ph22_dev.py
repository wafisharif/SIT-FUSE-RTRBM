"""Batch 22 development evaluation (PREREGISTRATION_22, development protocol). AB06-AB14 only.
For one input (P14 | R3) and split seed: fit label-free planes on the split's 5 training subjects, run every tracker
setting on whole trials, calibrate (sign, offset) on the training subjects, score the 4 held-out subjects (va + te).
usage: python3 cm_ph22_dev.py INP SEED [SEED ...]  -> ph22/dev_<INP>_s<seed>.json
       LF22_CONF=1 ... (confirmation mode, used only after frozen.json exists; evaluates AB15-AB30 for one config)"""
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
import cm_lf_run as LR
from sit_fuse_rtrbm.temporal.phase_estimator import PLL, PlaneProjector, apply_calibration, calibrate, wrap

OUT = f"{HERE}/ph22"
R3 = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")
TRACKERS = ["none"] + [f"pll{wn}{'w' if wt else ''}" for wn in (2, 4, 8, 16) for wt in (False, True)]
FEATS = ["RT", "RT0", "LIN"]
PLANES = ["pca2", "jpca"]
AO_NAME = "AO_w4.0_a2.0"


def circ(pred, true_pct):
    return np.abs(wrap(pred - 2 * np.pi * true_pct / 100.0)) / (2 * np.pi) * 100.0


def channels(inp):
    import cm_split as S
    cols = S.global_data()[3]
    return list(range(14)) if inp == "P14" else [cols.index(c) for c in R3]


def model_path(inp, name, seed):
    d = "P_all" if inp == "P14" else "R3_all"
    return f"{HERE}/runs/{d}/{name}_s{seed}/m.pt"


def trial_feats(kind, tr, sc, ch, model=None, diff_scale=None):
    """per-frame features of one whole trial."""
    Z = ((tr["P"] - sc.mean_) / sc.scale_).astype(np.float32)[:, ch]
    if kind == "LIN":
        dZ = np.vstack([np.zeros((1, Z.shape[1]), np.float32), np.diff(Z, axis=0)])
        F = np.concatenate([Z, dZ], axis=1).astype(np.float64)
        return F if diff_scale is None else F / diff_scale
    import torch
    with torch.no_grad():
        return model.forward(torch.as_tensor(Z[None])).numpy()[0].astype(np.float64)


_FC = {}


def subject_feats(kind, s, sc, ch, model, batch=16, cache=True):
    """features of every trial of subject s; RT kinds run model.forward on zero-padded batches of trials (padding sits
    at the end, so it never feeds earlier frames). Cached for the current split (cache cleared by run_split)."""
    key = (kind, s)
    if key in _FC:
        return _FC[key]
    trs = D.subject(s)
    if kind == "LIN":
        out = [trial_feats(kind, tr, sc, ch).astype(np.float32) for tr in trs]
    else:
        import torch
        out = [None] * len(trs)
        order = np.argsort([len(t["P"]) for t in trs])
        for b in range(0, len(order), batch):
            ids = order[b:b + batch]
            L = max(len(trs[i]["P"]) for i in ids)
            x = np.zeros((len(ids), L, len(ch)), np.float32)
            for j, i in enumerate(ids):
                x[j, :len(trs[i]["P"])] = ((trs[i]["P"] - sc.mean_) / sc.scale_)[:, ch]
            with torch.no_grad():
                h = model.forward(torch.as_tensor(x)).numpy()
            for j, i in enumerate(ids):
                out[i] = h[j, :len(trs[i]["P"])].astype(np.float32)
    if cache:
        _FC[key] = out
    return out


def score_frames(tr, decision):
    """scored frames on the right leg: t%5==0, t>=120, finite phase, group (decision groups or all >= 0)."""
    return D.scored(tr, "R", D.DECISION if decision else None)


def tracker_obj(name):
    if name == "none":
        return None
    wt = name.endswith("w")
    return PLL(wn=float(name[3:].rstrip("w")), weighted=wt)


def run_split(inp, seed, eval_subjects=None, configs=None, out_file=None):
    import torch
    import cm_rep  # noqa: F401  (sys.path for unpickling the models)
    import cm_split as S
    torch.set_num_threads(2)
    out_file = out_file or f"{OUT}/dev_{inp}_s{seed}.json"
    if os.path.exists(out_file):
        return
    t0 = time.time()
    sp = S.get_split(seed, "P"); sc = sp["sc"]
    tr_subj = [S.SUBJECTS[i] for i in sp["tr_subj"]]
    held = eval_subjects or [S.SUBJECTS[i] for i in list(sp["va_subj"]) + list(sp["te_subj"])]
    assert not set(tr_subj) & set(held)
    ch = channels(inp)
    feats_needed = sorted({c.split("|")[0] for c in configs}) if configs else FEATS
    models = {}
    for kind, name in (("RT", "canon_wp1"), ("RT0", "w0")):
        if kind in feats_needed:
            m = torch.load(model_path(inp, name, seed), weights_only=False); m.eval(); models[kind] = m
    # ---- pass 1: training-subject features at scored decision frames and one frame earlier
    Xtr = {k: [] for k in feats_needed}; Xpv = {k: [] for k in feats_needed}
    _FC.clear()
    for s in tr_subj:
        fs = {k: subject_feats(k, s, sc, ch, models.get(k)) for k in feats_needed}
        for i, tr in enumerate(D.subject(s)):
            c = score_frames(tr, True)
            if not len(c):
                continue
            for k in feats_needed:
                F = fs[k][i].astype(np.float64)
                Xtr[k].append(F[c]); Xpv[k].append(F[c - 1])
    Xtr = {k: np.concatenate(v) for k, v in Xtr.items()}; Xpv = {k: np.concatenate(v) for k, v in Xpv.items()}
    planes, diff_scale = {}, None
    if "LIN" in feats_needed:
        nC = len(ch)
        diff_scale = np.r_[np.ones(nC), Xtr["LIN"][:, nC:].std(0)]
    for k in feats_needed:
        for pl in PLANES:
            if configs and not any(c.startswith(f"{k}|{pl}|") for c in configs):
                continue
            planes[(k, pl)] = PlaneProjector(method=pl).fit(Xtr[k], Xpv[k], scale=diff_scale if k == "LIN" else None)
    del Xtr, Xpv
    # ---- pass 2: raw phase and radius on whole trials for every subject used
    raw = {}   # (subject, trial index) -> {(k, pl): (psi, r)}
    for s in tr_subj + held:
        fs = {k: subject_feats(k, s, sc, ch, models.get(k), cache=False) for k in feats_needed}
        for i, tr in enumerate(D.subject(s)):
            d = {}
            for k in feats_needed:
                F = fs[k][i].astype(np.float64)
                for pl in PLANES:
                    if (k, pl) in planes:
                        d[(k, pl)] = planes[(k, pl)].transform(F)
            raw[(s, i)] = d
    _FC.clear()
    print(inp, "seed", seed, "features+planes", round(time.time() - t0), "s", flush=True)
    res = {"inp": inp, "seed": seed, "tr_subj": tr_subj, "held": held, "est": {}, "planes": {}}
    for (k, pl), pp in planes.items():
        res["planes"][f"{k}|{pl}"] = {"direction": pp.direction_, "median_radius": pp.median_radius_}
    cfgs = configs or [f"{k}|{pl}|{t}" for k in FEATS for pl in PLANES for t in TRACKERS]
    for cfg in cfgs:
        k, pl, tn = cfg.split("|")
        trk = tracker_obj(tn)

        def phases(s, decision):
            P_, Y_, G_ = [], [], []
            for i, tr in enumerate(D.subject(s)):
                c = score_frames(tr, decision)
                if not len(c):
                    continue
                psi, r = raw[(s, i)][(k, pl)]
                ph = psi if trk is None else trk.run(psi, r)
                P_.append(ph[c]); Y_.append(tr["phR"][c]); G_.append(tr["grp"][c])
            return np.concatenate(P_), np.concatenate(Y_), np.concatenate(G_)
        tr_ph = [phases(s, True) for s in tr_subj]
        sg, dl = calibrate(np.concatenate([x[0] for x in tr_ph]), np.concatenate([x[1] for x in tr_ph]))
        res["est"][cfg] = {"_cal": [int(sg), float(dl)]}
        for s in held:
            p, y, g = phases(s, False)
            res["est"][cfg][s] = {"R": LR.summarize(circ(apply_calibration(p, sg, dl), y), g)}
    # ---- AO comparator: frozen gains, calibration refit on this split's training subjects
    if not configs:
        def ao_ph(s, decision):
            ft = LR.frame_table(s); ps = np.load(f"{HERE}/lf/psi_{s}.npz")[AO_NAME]
            m = np.isfinite(ft["phR"]) & (np.isin(ft["grp"], D.DECISION) if decision else True)
            return ps[m], ft["phR"][m], ft["grp"][m]
        tr_ph = [ao_ph(s, True) for s in tr_subj]
        sg, dl = calibrate(np.concatenate([x[0] for x in tr_ph]), np.concatenate([x[1] for x in tr_ph]))
        res["est"]["AO"] = {"_cal": [int(sg), float(dl)]}
        for s in held:
            p, y, g = ao_ph(s, False)
            res["est"]["AO"][s] = {"R": LR.summarize(circ(apply_calibration(p, sg, dl), y), g)}
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    json.dump(res, open(out_file + ".tmp", "w"), indent=1); os.replace(out_file + ".tmp", out_file)
    print(inp, "seed", seed, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    inp = sys.argv[1]; assert inp in ("P14", "R3")
    for a in sys.argv[2:]:
        run_split(inp, int(a))
