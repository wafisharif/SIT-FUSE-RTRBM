"""Pre-registered tests of PREREGISTRATION_14 -> novelty_report.txt, novelty_verdicts.json"""
import json, sys
import numpy as np
from scipy import stats
sys.path.insert(0, ".")
import cm_analyze as A

R = [json.load(open(f"novelty_eval/s{s}.json")) for s in range(1, 11)]
L = []
def p(*a):
    L.append(" ".join(str(x) for x in a)); print(L[-1])

def arr(g, m, k):
    return np.array([r[g][m][k] for r in R], float)

def noninf(a, b, margin):
    d = a - b
    m, lo, hi, _ = A.contrast(a, b)
    return m, lo, hi, float(stats.ttest_1samp(d + margin, 0.0, alternative="greater").pvalue)

p("library NoveltyMonitor.score vs reference rbm_scores['fe'], max |diff| over splits:", max(r["monitor_vs_reference_max_diff"] for r in R))
p("StreamingNoveltyScorer loop vs batched moving average (split 1) max |diff|:", R[0]["scorer_vs_batch_max_diff"])
V = {}
for g, gl in (("new", "NEW SUBJECTS (primary)"), ("orig", "ORIGINAL TEST SUBJECTS")):
    p(f"\n=== {gl}: window level, threshold = 95th percentile of validation-subject familiar windows (mean over 10 splits) ===")
    for m in ("fe", "mahal_frame", "ar5", "pca_win", "gru_ae"):
        p(f"{m:12s} FPR {arr(g,m,'fpr').mean():.3f} [{arr(g,m,'fpr').min():.3f},{arr(g,m,'fpr').max():.3f}]  TPR {arr(g,m,'tpr').mean():.3f} (ramp {arr(g,m,'tpr_ramp').mean():.3f}, stair {arr(g,m,'tpr_stair').mean():.3f})  AUROC {arr(g,m,'auroc').mean():.3f}")
    fq = {q: np.mean([r[g]["fe"]["fpr_q"][q] for r in R]) for q in ("0.9", "0.95", "0.99")}
    p("fe FPR by calibration quantile (nominal 0.10 / 0.05 / 0.01):", {q: round(v, 3) for q, v in fq.items()})
    sub = np.array([v for r in R for v in r[g]["fe"]["fpr_by_subject"].values()])
    p(f"fe FPR per subject over all splits: median {np.median(sub):.3f}, 10th-90th pct [{np.percentile(sub,10):.3f},{np.percentile(sub,90):.3f}], min {sub.min():.3f}, max {sub.max():.3f}, share of subject-splits in [0.03,0.10]: {np.mean((sub>=.03)&(sub<=.10)):.2f}")
    f = arr(g, "fe", "fpr").mean()
    V[f"N1_{g}"] = dict(mean_fpr=float(f), in_range=bool(0.03 <= f <= 0.10))
    p(f"N1 ({g}): mean FPR {f:.3f} in [0.03,0.10]? {'SUPPORTED' if 0.03 <= f <= 0.10 else 'NOT SUPPORTED'}")
p("\n--- N2 (new subjects): TPR fe > baseline, Holm over 3 ---")
bs = ["mahal_frame", "ar5", "pca_win"]
cs = [A.contrast(arr("new", "fe", "tpr"), arr("new", b, "tpr")) for b in bs]
adj = A.holm([c[3] for c in cs])
for b, c, a in zip(bs, cs, adj):
    ok = a < 0.05 and c[1] > 0
    V[f"N2_{b}"] = dict(d=c[0], lo=c[1], hi=c[2], holm=float(a), supported=bool(ok))
    p(f"  fe vs {b:12s} d={c[0]:+.3f} CI[{c[1]:+.3f},{c[2]:+.3f}] holm={a:.3g} -> {'SUPPORTED' if ok else 'not supported'}")
p("  (note: baselines have different FPRs at the same nominal threshold; see table above)")
p("\n--- streaming (moving-average of 30 frames, state carried), threshold from validation-subject familiar streams ---")
for g, key in (("new", "stream_new"), ("orig", "stream_orig")):
    S = lambda k: np.array([r[key][k] for r in R], float)
    p(f"{g}: alarm familiar {S('alarm_fam').mean():.3f} [{S('alarm_fam').min():.3f},{S('alarm_fam').max():.3f}], alarm novel {S('alarm_nov').mean():.3f}; AUROC stream {S('auroc_stream').mean():.3f} vs window {S('auroc_window').mean():.3f}; corr {S('corr_stream_window').mean():.4f}")
    p(f"   trial-level: novel trials with >=1 alarm {S('trial_detect_novel').mean():.3f}, familiar trials with >=1 alarm {S('trial_false_alarm_familiar').mean():.3f}; false alarms per minute on familiar trials (block-level) {S('false_alarms_per_min_familiar').mean():.1f}")
    if g == "new":
        m, lo, hi, pv = noninf(S("auroc_stream"), S("auroc_window"), 0.03)
        V["N3"] = dict(d=m, lo=lo, hi=hi, p=pv, supported=bool(pv < 0.05 and lo > -0.03))
        p(f"N3 AUROC stream - window: d={m:+.4f} CI[{lo:+.4f},{hi:+.4f}] p={pv:.3g} -> {'SUPPORTED' if V['N3']['supported'] else 'not supported'}")
        c = A.contrast(S("alarm_nov"), S("alarm_fam"))
        fam = S("alarm_fam").mean()
        V["N4"] = dict(d=c[0], lo=c[1], hi=c[2], p=c[3], alarm_fam=float(fam), supported=bool(c[1] > 0 and 0.03 <= fam <= 0.10))
        p(f"N4 alarm novel - familiar: d={c[0]:+.3f} CI[{c[1]:+.3f},{c[2]:+.3f}] p={c[3]:.3g}; familiar alarm fraction {fam:.3f} in [0.03,0.10]? {0.03<=fam<=0.10} -> {'SUPPORTED' if V['N4']['supported'] else 'NOT SUPPORTED (calibration part fails)' if c[1]>0 else 'not supported'}")
open("novelty_report.txt", "w").write("\n".join(L))
json.dump(V, open("novelty_verdicts.json", "w"), indent=1)
