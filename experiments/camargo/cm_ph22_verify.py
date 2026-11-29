"""Batch 22 independent verification. usage: python3 cm_ph22_verify.py [part ...]  parts: order recompute stats"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import cm_lf_data as D

OUT = f"{HERE}/ph22"
OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def circ(pred, true_pct):
    return np.abs(np.angle(np.exp(1j * (pred - 2 * np.pi * true_pct / 100)))) / (2 * np.pi) * 100


def part_order():
    t_fr = os.path.getmtime(f"{OUT}/frozen.json")
    devs = [f for f in os.listdir(OUT) if f.startswith("dev_") and f.endswith(".json")]
    confs = [f"conf_s{s}.json" for s in range(1, 11)]
    check("all 20 development files predate frozen.json", len(devs) == 20 and all(os.path.getmtime(f"{OUT}/{f}") < t_fr for f in devs))
    check("all 10 confirmation files postdate frozen.json", all(os.path.getmtime(f"{OUT}/{f}") > t_fr for f in confs))
    seen = set()
    for f in devs:
        r = json.load(open(f"{OUT}/{f}"))
        seen |= set(r["held"]) | set(r["tr_subj"])
        for cfg, v in r["est"].items():
            seen |= {k for k in v if not k.startswith("_")}
    check("no confirmation subject appears in any development file", not (seen & set(D.CONF)), str(sorted(seen)))
    fr = json.load(open(f"{OUT}/frozen.json"))
    check("frozen choice follows the selection rule output", fr["X"] == "RT|jpca|pll2" and fr["LIN"] == "LIN|jpca|pll2" and fr["input"] == "P14")


def part_recompute():
    """independent re-implementation for split 7, three confirmation subjects: own jPCA (eigen-decomposition of the
    least-squares skew generator solved in closed form over vec(M)), own PLL loop, brute-force calibration."""
    import torch
    import cm_rep  # noqa
    import cm_split as S
    stored = json.load(open(f"{OUT}/conf_s7.json"))
    sp = S.get_split(7, "P"); sc = sp["sc"]; tr_subj = [S.SUBJECTS[i] for i in sp["tr_subj"]]
    check("split 7 training subjects match", tr_subj == stored["tr_subj"])
    m = torch.load(f"{HERE}/runs/P_all/canon_wp1_s7/m.pt", weights_only=False); m.eval()

    def hid(tr):
        z = torch.as_tensor(((tr["P"] - sc.mean_) / sc.scale_).astype(np.float32)[None])
        with torch.no_grad():
            return m.forward(z).numpy()[0].astype(np.float64)
    X, Xp = [], []
    for s in tr_subj:
        for tr in D.subject(s):
            c = D.scored(tr, "R", D.DECISION)
            if len(c):
                h = hid(tr); X.append(h[c]); Xp.append(h[c - 1])
    X, Xp = np.concatenate(X), np.concatenate(Xp)
    mu = X.mean(0)
    U, Sv, Vt = np.linalg.svd(X - mu, full_matrices=False)
    V = Vt[:6].T
    Y, dY = (X - mu) @ V, (X - Xp) @ V
    # closed-form least squares over the 15 upper-triangle entries (different code path from fit_skew)
    pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    G = np.zeros((len(pairs), len(pairs))); bvec = np.zeros(len(pairs))
    cols = []
    for (i, j) in pairs:
        Bm = np.zeros((6, 6)); Bm[i, j], Bm[j, i] = 1, -1
        cols.append((Y @ Bm).ravel())
    A = np.stack(cols, 1)
    coef = np.linalg.solve(A.T @ A, A.T @ dY.ravel())
    M = np.zeros((6, 6))
    for c_, (i, j) in zip(coef, pairs):
        M[i, j], M[j, i] = c_, -c_
    w, vec = np.linalg.eig(M); k = int(np.argmax(np.abs(w.imag)))
    u = vec[:, k].real; u /= np.linalg.norm(u); q = vec[:, k].imag; q -= (q @ u) * u; q /= np.linalg.norm(q)
    Bp = V @ np.stack([u, q], 1)

    def psi_of(h):
        z = (h - mu) @ Bp
        return np.arctan2(z[:, 1], z[:, 0])
    dirn = 1 if np.angle(np.exp(1j * (psi_of(X) - psi_of(Xp)))).mean() >= 0 else -1

    def pll(psi):
        dt = 1 / 60; wn, ze = 2.0, 0.707; k1, k2 = 2 * ze * wn * dt, (wn * dt) ** 2
        out = np.empty(len(psi)); ph, om = psi[0] % (2 * np.pi), 2 * np.pi / 1.1; out[0] = ph
        for t in range(1, len(psi)):
            pr = ph + om * dt; e = np.angle(np.exp(1j * (psi[t] - pr)))
            ph = (pr + k1 * e) % (2 * np.pi); om = min(max(om + k2 * e / dt, 2 * np.pi * 0.3), 2 * np.pi * 3); out[t] = ph
        return out

    def tracked(s, decision):
        P_, Y_, G_ = [], [], []
        for tr in D.subject(s):
            c = D.scored(tr, "R", D.DECISION if decision else None)
            if len(c):
                p = pll(np.mod(dirn * psi_of(hid(tr)), 2 * np.pi)); P_.append(p[c]); Y_.append(tr["phR"][c]); G_.append(tr["grp"][c])
        return np.concatenate(P_), np.concatenate(Y_), np.concatenate(G_)
    trp = [tracked(s, True) for s in tr_subj]
    P, Yt = np.concatenate([x[0] for x in trp]), np.concatenate([x[1] for x in trp])
    best = min(((np.mean(circ(sg * P[::4] + dd, Yt[::4])), sg, dd) for sg in (1, -1) for dd in np.arange(0, 2 * np.pi, np.pi / 1800)))
    _, sg, dd = best
    cal = stored["est"]["X"]["_cal"]["R"]
    check("independent calibration agrees", sg == cal[0] and abs(np.angle(np.exp(1j * (dd - cal[1])))) < np.radians(0.3),
          f"{sg},{dd:.4f} vs {cal}")
    for s in ("AB17", "AB23", "AB28"):
        p, y, g = tracked(s, False)
        e = circ(sg * p + dd, y)
        st = stored["est"]["X"][s]["R"]
        for grp in ("LG", "SD", "TR"):
            gi = D.GROUPS.index(grp)
            check(f"X split 7 {s} {grp}: independent {e[g == gi].mean():.3f} vs stored {st[grp][0]:.3f}",
                  abs(e[g == gi].mean() - st[grp][0]) < 0.03 and (g == gi).sum() == st[grp][2])
        dm = np.isin(g, D.DECISION)
        check(f"X split 7 {s} overall", abs(e[dm].mean() - st["ALL"][0]) < 0.03, f"{e[dm].mean():.3f} vs {st['ALL'][0]:.3f}")


def part_stats():
    v = json.load(open(f"{OUT}/verdicts.json"))
    for k, t in v["tests"].items():
        d = np.array(t["per_subject"])
        signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
        pe = np.mean(np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12)
        check(f"{k}: exact sign-flip p {pe:.2e} (stored {t['p']:.2e})", abs(np.log10(pe) - np.log10(t["p"])) < 0.35 if pe < .01 else abs(pe - t["p"]) < .01)
    base = json.load(open(f"{HERE}/lf/base.json"))
    ao = np.array([base["est"]["AO_w4.0_a2.0"][s]["R"]["SD"][0] for s in D.CONF])
    runs = [json.load(open(f"{OUT}/conf_s{s}.json")) for s in range(1, 11)]
    x = np.array([np.mean([r["est"]["X"][s]["R"]["SD"][0] for r in runs]) for s in D.CONF])
    check("C1 differences re-derived from raw files", np.allclose(ao - x, v["tests"]["C1: AO - X at SD"]["per_subject"]))
    # exact Holm: smallest possible two-sided p with 13 subjects is 2/8192; five contrasts -> Holm <= 5 * 2/8192 = .0012
    check("all five Holm p below .05 using exact p values", all(5 * max(np.mean(np.abs((np.array(list(itertools.product([-1, 1], repeat=13))) *
          np.array(t["per_subject"])).mean(1)) >= abs(np.mean(t["per_subject"])) - 1e-12), 1e-9) < 0.05 for t in v["tests"].values()))


if __name__ == "__main__":
    for p in (sys.argv[1:] or ["order", "stats", "recompute"]):
        globals()["part_" + p]()
    print(f"{sum(OK)}/{len(OK)} checks passed")
