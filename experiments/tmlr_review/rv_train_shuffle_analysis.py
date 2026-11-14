"""PREREGISTRATION_18 analysis: ordered-trained vs frame-shuffle-trained RTRBM (W' x1, lr 0.1) on cohort 1, splits 11-20. Writes out/train_shuffle.txt/json."""
import os, sys, json
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments/tmlr_review")
from rv_stats import Appearances, subject_diffs, subject_inference, holm, paired_seed_contrast
C = "experiments/tmlr_review/cache/c1"; OUT = "experiments/tmlr_review/out"; S = list(range(11, 21)); PR = ("rf", "lin")
M = os.environ.get("MODEL", "canon_wp1")
KEY = {"ordered": M + "_s{s}", "shuffle-trained": M + "_s{s}_ftshuf", "W'=0": "w0_s{s}"}
DIR = {"ordered": "experiments/signfix_rerun/imu/" + M + "_s{s}", "shuffle-trained": "experiments/tmlr_review/runs/c1/" + M + "_s{s}_ftshuf", "W'=0": "experiments/signfix_rerun/imu/w0_s{s}"}
lines = []; res = {}
def P(x=""): lines.append(x); print(x)
# gate 3: all runs finished, none diverged
for s in S:
    r = json.load(open(DIR["shuffle-trained"].format(s=s) + "/result.json")); assert not r.get("diverged") and r["lr"] == 0.1 and r["wpm"] == {"canon_wp1": 1.0, "canon": 0.01}[M], (s, r)
    h = json.load(open(DIR["shuffle-trained"].format(s=s) + "/h.json")); assert h["epoch"] == 30
ref = {s: np.load(f"{C}/{KEY['ordered'].format(s=s)}.npz")["te_subj"] for s in S}
def app(m, pr):
    n, cor = {}, {}
    for s in S:
        z = np.load(f"{C}/{KEY[m].format(s=s)}.npz"); assert np.array_equal(z["te_subj"], ref[s]); u = np.unique(z["te_subj"])
        n[s] = {int(j): int((z["te_subj"] == j).sum()) for j in u}; cor[s] = {int(j): int(z["correct_" + pr][z["te_subj"] == j].sum()) for j in u}
    return Appearances(n, cor)
acc = lambda m, pr: np.array([np.load(f"{C}/{KEY[m].format(s=s)}.npz")["correct_" + pr].mean() for s in S])
P("Cohort 1, splits 11-20. Mean split-level accuracy and reconstruction MSE")
for m in KEY:
    R = [json.load(open(DIR[m].format(s=s) + "/result.json")) for s in S]
    P(f"  {m:16s} RF {acc(m, 'rf').mean():.3f}  linear {acc(m, 'lin').mean():.3f}  val MSE {np.mean([r['val_mse_final'] for r in R]):.1f}  test MSE {np.mean([r['test_mse'] for r in R]):.1f}")
P("\nPrimary (pre-registered): ordered-trained minus shuffle-trained, subject level, Holm over 2 probes")
prim = [(pr, subject_inference(subject_diffs(app("ordered", pr), app("shuffle-trained", pr))[1])) for pr in PR]; adj = holm([x[1]["p"] for x in prim])
for (pr, inf), a in zip(prim, adj):
    sl = paired_seed_contrast(acc("ordered", pr), acc("shuffle-trained", pr))
    P(f"  {pr:3s} {inf['mean']:+.3f} 95% CI [{inf['lo']:+.3f}, {inf['hi']:+.3f}]  perm p={inf['p']:.4g}  Holm={a:.4g}  positive in {inf['share_pos']*100:.0f}% of {inf['n']} subjects | split-level {sl[0]:+.3f} [{sl[1]:+.3f}, {sl[2]:+.3f}] p={sl[3]:.3g}")
    res[f"primary_{pr}"] = dict(inf, holm=float(a), split=sl)
P("  decision (rule fixed in advance): " + ("SUPPORTED - the RF gain depends on frame order seen during training" if (res["primary_rf"]["mean"] > 0 and res["primary_rf"]["holm"] < 0.05) else "NOT SUPPORTED for the random-forest probe"))
P("\nSecondary (descriptive): shuffle-trained minus W'=0, and share of the ordered-vs-W'=0 gain removed by shuffled training")
for pr in PR:
    d2 = subject_inference(subject_diffs(app("shuffle-trained", pr), app("W'=0", pr))[1]); g = subject_inference(subject_diffs(app("ordered", pr), app("W'=0", pr))[1])
    share = res[f"primary_{pr}"]["mean"] / g["mean"]
    P(f"  {pr:3s} shuffle-trained - W'=0: {d2['mean']:+.3f} [{d2['lo']:+.3f}, {d2['hi']:+.3f}] p={d2['p']:.4g} | ordered - W'=0: {g['mean']:+.3f} | share of gain removed: {share*100:.0f}%")
    res[f"secondary_{pr}"] = dict(shuf_vs_w0=d2, ordered_vs_w0=g, share_removed=float(share))
json.dump(res, open(f"{OUT}/train_shuffle{'' if M == 'canon_wp1' else '_' + M}.json", "w"), indent=1, default=float); open(f"{OUT}/train_shuffle{'' if M == 'canon_wp1' else '_' + M}.txt", "w").write("\n".join(lines))
