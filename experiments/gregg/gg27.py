"""PREREGISTRATION_27: does the recurrent connection matter more as the data get harder?
Ladder C (observability) and Ladder B (simulated wearable sensor error) on the Gregg segment-inclination input (SEG7).

usage:  GG_INPUT=SEG7 python3 gg27.py train SECONDS LEVEL:FOLD:MODEL ...   (MODEL in canon_wp1, w0; resumable)
        GG_INPUT=SEG7 python3 gg27.py eval LEVEL SEV FOLD ...             (SEV in S0 S1 S2 S3; S1-S3 only with C7)
Outputs: gg/models_27/<LEVEL>/<MODEL>_f<fold>/ ; gg/p27_<LEVEL>_<SEV>_f<fold>.json (+ .npz per-frame errors).

Frozen choices (PREREGISTRATION_27):
  levels   C7 = all seven inclinations (the batch 25/26 models_SEG7 are reused unchanged)
           C4 = pelvis, right thigh, right shank, right foot
           C2 = right thigh, right shank
           C1 = right thigh
  training windows are selected exactly as for SEG7 (gg_run.windows on all seven channels) and then cut to the
  level's columns, so every level trains on the same frames; recipe, seeds and epochs as gg_run.train.
  estimator: jPCA plane, select="harmonic", PLL wn = 2, sign + offset calibration on the training participants.
"""
import json
import os
import sys
import time

os.environ.setdefault("GG_INPUT", "SEG7")
os.environ.setdefault("GG_SELECT", "harmonic")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gg_data as G
import gg_run as GR
import cm_lf_est as E
import cm_run as R
from sit_fuse_rtrbm.temporal.phase_estimator import UnsupervisedPhaseEstimator

assert GR.INPUT in ("SEG7", "G12") and GR.SELECT == "harmonic" and GR.SCOREMASK == "own"
OUT = GR.OUT
if GR.INPUT == "SEG7":
    LEVELS = {"C7": [0, 1, 2, 3, 4, 5, 6], "C4": [0, 2, 4, 6], "C2": [2, 4], "C1": [2]}
    FULL = "C7"
else:   # joint-angle replication: pelvis tilt/obliquity + right hip x,y,z + right knee + right ankle; hip + knee; hip
    LEVELS = {"J12": list(range(12)), "J7": [0, 1, 5, 6, 7, 9, 11], "J2": [5, 9], "J1": [5]}
    FULL = "J12"
THIGH = G.SEG_R_THIGH if GR.INPUT == "SEG7" else G.HIP_R     # AO channel (right thigh / right hip flexion), in every level
AO_NAME = "AO-thigh" if GR.INPUT == "SEG7" else "AO-hip"
# Ladder B severities: (white noise SD deg, mounting offset SD deg, drift random-walk deg per sqrt(s))
SEVERITY = {"S0": (0.0, 0.0, 0.0), "S1": (0.5, 2.0, 0.02), "S2": (1.0, 5.0, 0.05), "S3": (2.0, 10.0, 0.10)}
FS = 60.0


def model_dir(level, model, fold):
    if level == FULL:
        return f"{GR.MODELS}/{model}_f{fold}"            # models_SEG7 (batches 25/26) or models (batch 24), unchanged
    return f"{OUT}/models_27/{level}/{model}_f{fold}"


class _Sc:
    def __init__(self, mean, scale):
        self.mean_, self.scale_ = mean, scale


def scaler(fold, cols):
    sc, W = GR.scaler(fold)                               # StandardScaler on all seven channels
    return _Sc(sc.mean_[cols], sc.scale_[cols]), W[:, :, cols]


def train(level, fold, model, deadline):
    assert level != FULL
    cols = LEVELS[level]
    out = model_dir(level, model, fold)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"):
        return "done"
    sc, W = scaler(fold, cols)
    Z = ((W - sc.mean_) / sc.scale_).astype(np.float32)
    rs = np.random.RandomState(fold)
    va = Z[np.sort(rs.choice(len(Z), max(1, len(Z) // 10), replace=False))]
    trw_s = Z[np.random.RandomState(fold).permutation(len(Z))]
    trd, vad = R.dset(trw_s), R.dset(va)
    P, H = f"{out}/m.pt", f"{out}/h.json"
    if os.path.exists(H):
        h = json.load(open(H)); m = torch.load(P, weights_only=False)
    else:
        torch.manual_seed(fold)
        m = R.V(n_visible=Z.shape[2], n_hidden=R.NH, learning_rate=0.3)
        if model == "w0":
            with torch.no_grad():
                m.W_prime.zero_()
        h = {"epoch": 0, "train": [], "val": [], "sig": [], "n_windows": int(len(Z)), "cols": cols}
    for ep in range(h["epoch"], R.TOTAL):
        if time.time() > deadline:
            return "partial"
        torch.manual_seed(fold * 1000 + ep)
        m.sigma.requires_grad_(ep >= R.WARM)
        if model == "w0":
            m.W_prime.requires_grad_(False)
        try:
            m.fit(trd, batch_size=R.BS, epochs=1)
        except RuntimeError as ex:
            json.dump({"model": model, "fold": fold, "level": level, "diverged": True, "epoch": ep, "error": str(ex)[:120]},
                      open(f"{out}/done.json", "w"))
            return "diverged"
        with torch.no_grad():
            vm, _ = m.reconstruct(vad)
        h["epoch"] = ep + 1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.mean()))
        torch.save(m, P + ".tmp"); os.replace(P + ".tmp", P)
        json.dump(h, open(H + ".tmp", "w")); os.replace(H + ".tmp", H)
    json.dump({"model": model, "fold": fold, "level": level, "n_windows": h["n_windows"], "train_mse_final": h["train"][-1],
               "sigma_mean": h["sig"][-1], "wprime_absmax": float(m.W_prime.detach().abs().max())},
              open(f"{out}/done.json", "w"), indent=1)
    return "done"


def corrupt(P, subj, trial_idx, sev):
    """simulated wearable orientation error on the seven inclinations of one test trial (deg, 60 Hz).
    Common random numbers: the same standard-normal draws are scaled by each severity."""
    sn, sb, sd = SEVERITY[sev]
    if sn == 0 and sb == 0 and sd == 0:
        return P
    rng = np.random.default_rng(np.random.SeedSequence([27, int(subj[2:]), trial_idx]))
    n, c = P.shape
    z_off = rng.standard_normal(c)
    z_noise = rng.standard_normal((n, c))
    z_walk = rng.standard_normal((n, c))
    drift = np.cumsum(z_walk, axis=0) * sd * np.sqrt(1.0 / FS)
    return (P.astype(np.float64) + sb * z_off + sn * z_noise + drift).astype(np.float32)


def evaluate(level, sev, fold):
    tag = f"p27_{level}_{sev}_f{fold}"
    f_out = f"{OUT}/{tag}.json"
    if os.path.exists(f_out):
        return
    assert sev == "S0" or GR.INPUT == "SEG7"
    assert level in LEVELS
    t0 = time.time()
    cols = LEVELS[level]; nC = len(cols); thigh = cols.index(THIGH)
    trs, tes = GR.fold_subjects(fold)
    sc, _ = scaler(fold, cols)
    models = {k: torch.load(f"{model_dir(level, n, fold)}/m.pt", weights_only=False).eval() for k, n in (("RT", "canon_wp1"), ("RT0", "w0"))}

    def sub(trials, s=None):
        out = []
        for i, t in enumerate(trials):
            P = t["P"] if s is None else corrupt(t["P"], s, i, sev)
            out.append(dict(t, P=np.ascontiguousarray(P[:, cols])))
        return out
    TR = {s: sub(GR.subj(s), s if s in tes else None) for s in trs + tes}
    res = {"fold": fold, "level": level, "cols": cols, "sev": sev, "train": trs, "test": tes, "est": {}}
    frames = {}

    def score(lab, phase_fn):
        tr_p = {s: phase_fn(s) for s in trs}
        P_ = np.concatenate([p[G.scored(t, "R", G.DECISION)] for s in trs for p, t in zip(tr_p[s], TR[s])])
        Y_ = np.concatenate([t["phR"][G.scored(t, "R", G.DECISION)] for s in trs for t in TR[s]])
        sg, dl = E.calibrate(P_, Y_)
        res["est"][lab] = {"_cal": [int(sg), float(dl)]}
        for s in tes:
            ps = phase_fn(s)
            idx = [G.scored(t, "R", None) for t in TR[s]]
            p = np.concatenate([q[i] for q, i in zip(ps, idx)]); y = np.concatenate([t["phR"][i] for t, i in zip(TR[s], idx)])
            g = np.concatenate([t["grp"][i] for t, i in zip(TR[s], idx)])
            e = E.circ_err_pct(E.apply_cal(p, sg, dl), y)
            res["est"][lab][s] = {"R": G.summarize(e, g)}
            frames[f"{lab}|{s}|err"] = e.astype(np.float32)
            if lab == "X":
                frames[f"{s}|grp"] = g
                frames[f"{s}|trial"] = np.concatenate([np.full(len(i), k, np.int32) for k, i in enumerate(idx)])
                frames[f"{s}|frame"] = np.concatenate(idx).astype(np.int32)
    for lab, kind in (("X", "RT"), ("X-w0", "RT0"), ("LIN", "LIN")):
        F = {s: GR.feats(kind, TR[s], sc, models.get(kind)) for s in trs + tes}
        Xs = np.concatenate([F[s][i][G.scored(t, "R", G.DECISION)] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        Xp = np.concatenate([F[s][i][G.scored(t, "R", G.DECISION) - 1] for s in trs for i, t in enumerate(TR[s])]).astype(np.float64)
        est = UnsupervisedPhaseEstimator(plane="jpca", tracker=dict(wn=2.0), select="harmonic")
        nF = Xs.shape[1] // 2
        if kind == "LIN":
            Zarg = Xs[:, :nF]
        else:
            Zarg = np.concatenate([((t["P"] - sc.mean_) / sc.scale_)[G.scored(t, "R", G.DECISION)] for s in trs for t in TR[s]]).astype(np.float64)
        est.fit(Xs, Xp, scale=np.r_[np.ones(nF), Xs[:, nF:].std(0)] if kind == "LIN" else None, Z=Zarg)
        res.setdefault("pair_scores", {})[lab] = est.projector.pair_scores_
        score(lab, lambda s: [est.track(*est.raw_phase(x.astype(np.float64))) for x in F[s]])
        del F
    allP = np.concatenate([t["P"] for s in trs for t in TR[s]]).astype(np.float64)
    mu, sd = allP.mean(0), allP.std(0)
    ao_ch = {s: [np.stack([E.ao((t["P"][:, j] - mu[j]) / sd[j], 4.0, 2.0)[0] for j in range(nC)], 1) for t in TR[s]] for s in trs + tes}
    score(AO_NAME, lambda s: [a[:, thigh] for a in ao_ch[s]])
    if nC > 1:
        cal = []
        for j in range(nC):
            P_ = np.concatenate([a[G.scored(t, "R", G.DECISION), j] for s in trs for a, t in zip(ao_ch[s], TR[s])])
            Y_ = np.concatenate([t["phR"][G.scored(t, "R", G.DECISION)] for s in trs for t in TR[s]])
            cal.append(E.calibrate(P_, Y_))

        def fused(s):
            return [np.mod(np.angle(sum(np.exp(1j * E.apply_cal(a[:, j], *cal[j])) for j in range(nC))), 2 * np.pi) for a in ao_ch[s]]
        score("AO-fused", fused)
    np.savez_compressed(f"{OUT}/{tag}.npz", **frames)
    json.dump(res, open(f_out + ".tmp", "w"), indent=1); os.replace(f_out + ".tmp", f_out)
    print(tag, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    os.environ["TQDM_DISABLE"] = "1"
    torch.set_num_threads(int(os.environ.get("GG27_THREADS", "2")))
    if sys.argv[1] == "train":
        dl = time.time() + float(sys.argv[2])
        for job in sys.argv[3:]:
            lv, fo, mo = job.split(":")
            st = train(lv, int(fo), mo, dl); print(job, st, flush=True)
            if st == "partial":
                break
    elif sys.argv[1] == "eval":
        lv, sv = sys.argv[2], sys.argv[3]
        for a in sys.argv[4:]:
            evaluate(lv, sv, int(a))
