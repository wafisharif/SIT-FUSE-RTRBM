"""POST HOC / exploratory (not pre-registered): why does the calibrated threshold not transfer, and what fixes it?
Window-level free energy on the 13 new subjects, 10 frozen 'lt' models. Three ways to set the 95% threshold:
 (a) as pre-registered: 2 validation subjects of the split;
 (b) leave-one-subject-out over the other 12 new subjects' familiar windows;
 (c) self-calibration: the subject's own familiar windows from alternate trials (trials 0,2,4,..), evaluated on the others."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
import cm_rep as P, cm_rep_data as D, cm_analyze as A

rows = []
for seed in range(1, 11):
    F = P.Frozen("P", "lt", seed)
    dfn, Wn = D.new_windows("P", F.sc)
    fe = F.score("canon:fe", Wn)
    mode, st = dfn["mode"].values, dfn.steady.values
    fam, nov = st & (mode <= 1), st & (mode >= 2)
    subj = dfn.subject.values
    tid = dfn.trial.astype("category").cat.codes.values
    # trial parity within subject
    par = np.zeros(len(dfn), int)
    for s in set(subj):
        u = sorted(set(tid[subj == s]))
        mp = {t: i % 2 for i, t in enumerate(u)}
        par[subj == s] = [mp[t] for t in tid[subj == s]]
    thr_a = json.load(open(f"novelty_eval/s{seed}.json"))["monitor_threshold"]
    for s in sorted(set(subj)):
        me = subj == s
        others = fam & ~me
        thr_b = np.quantile(fe[others], 0.95)
        cal = fam & me & (par == 0)
        test_f, test_n = fam & me & (par == 1), nov & me & (par == 1)
        if cal.sum() < 30 or test_f.sum() < 30 or test_n.sum() < 30:
            continue
        thr_c = np.quantile(fe[cal], 0.95)
        rows.append(dict(seed=seed, subj=s, **{f"fpr_{k}": float((fe[test_f] > t).mean()) for k, t in zip("abc", (thr_a, thr_b, thr_c))},
                         **{f"tpr_{k}": float((fe[test_n] > t).mean()) for k, t in zip("abc", (thr_a, thr_b, thr_c))}))
json.dump(rows, open("novelty_persubject.json", "w"))
for k, nm in zip("abc", ("(a) 2 validation subjects (pre-registered)", "(b) leave-one-out over 12 other new subjects", "(c) own familiar trials (alternate trials)")):
    f = np.array([r[f"fpr_{k}"] for r in rows]); t = np.array([r[f"tpr_{k}"] for r in rows])
    print(f"{nm:48s} FPR mean {f.mean():.3f} median {np.median(f):.3f} [10-90%: {np.percentile(f,10):.3f}, {np.percentile(f,90):.3f}]  share in [.03,.10] {np.mean((f>=.03)&(f<=.10)):.2f}  TPR mean {t.mean():.3f}  n={len(f)}")
