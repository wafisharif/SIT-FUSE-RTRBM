"""R1: overlap between the data used for hyperparameter selection (seed 42) and the test sets of the reported splits. Descriptive, no test (PREREGISTRATION_17 R1 + Addendum A).
The seed-42 tuning runs fit the seed-42 TRAIN set and were scored on the seed-42 VALIDATION set. For each reported split s the script counts how many of the seed-42 validation (and training) units are in
split s's TEST set, how many units are in at least one reported test set, and how many of split s's test units were seen by the tuning runs (train or val). Units: subjects (gait), episodes (reach).
Splits are rebuilt with the same functions as the experiments (split_imu_subjects; reach np.random.seed(seed) permutation of the sorted episode files, 70/15/15). Writes out/overlap.txt/json."""
import os, sys, glob, json
import numpy as np
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, f"{REPO}/experiments")
from imu_data_utils import split_imu_subjects
OUT = "experiments/tmlr_review/out"; lines = []; res = {}
def P(*a):
    lines.append(" ".join(str(x) for x in a)); print(lines[-1])
def reach_split(seed):
    files = sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy")); np.random.seed(seed); idx = np.random.permutation(len(files)); ntr = int(.7 * len(files)); nv = int(.85 * len(files))
    f = lambda ix: {os.path.basename(files[i]) for i in ix}
    return dict(train=f(idx[:ntr]), val=f(idx[ntr:nv]), test=f(idx[nv:]))
def gait_split(d, seed):
    sp = split_imu_subjects(d, seed=seed); return dict(train=set(sp["train_subjects"]), val=set(sp["val_subjects"]), test=set(sp["test_subjects"]))
CASES = [("Reach (episodes), splits 1-10", reach_split, None, list(range(1, 11))), ("Cohort 1 (subjects), splits 11-20 (reported)", gait_split, "data/imu_full", list(range(11, 21))),
         ("Cohort 1 (subjects), splits 1-10 (exploration, not reported)", gait_split, "data/imu_full", list(range(1, 11))), ("Cohort 2 (subjects), splits 1-10", gait_split, "data/bailey2021_npy", list(range(1, 11)))]
for name, fn, d, seeds in CASES:
    t = fn(42) if d is None else fn(d, 42); S = {s: (fn(s) if d is None else fn(d, s)) for s in seeds}
    N = len(t["train"]) + len(t["val"]) + len(t["test"]); tests = set().union(*[S[s]["test"] for s in seeds])
    P("=" * 100); P(f"{name}: {N} units; seed-42 train {len(t['train'])}, val {len(t['val'])}, test {len(t['test'])}")
    v_in = t["val"] & tests; tr_in = t["train"] & tests
    P(f"  seed-42 validation units that are a test unit in at least one reported split: {len(v_in)} of {len(t['val'])}")
    P(f"  seed-42 training units that are a test unit in at least one reported split:   {len(tr_in)} of {len(t['train'])}")
    P(f"  units used for tuning (seed-42 train or val) that appear in some reported test set: {len((t['train'] | t['val']) & tests)} of {len(t['train'] | t['val'])}; units in some reported test set in total: {len(tests)}")
    per = []
    for s in seeds:
        te = S[s]["test"]; a = len(t["val"] & te); b = len(t["train"] & te); per.append((s, len(te), a, b, len(te) - len(te & t["test"])))
    P("  per split: test units | in seed-42 validation | in seed-42 training | seen by the tuning runs (train or val)")
    for s, n, a, b, seen in per: P(f"     s{s}: {n:3d} | {a:2d} | {b:3d} | {a + b:3d} of {n} ({(a + b) / n * 100:.0f}%)")
    P(f"  mean over splits: {np.mean([p[2] for p in per]):.2f} test units in the seed-42 validation set (validation set size {len(t['val'])}); {np.mean([(p[2] + p[3]) / p[1] for p in per]) * 100:.0f}% of test units were in the tuning train or validation data")
    res[name] = dict(n=N, val_in_some_test=len(v_in), n_val=len(t["val"]), train_in_some_test=len(tr_in), n_train=len(t["train"]), per_split=[dict(split=s, n_test=n, in_val=a, in_train=b) for s, n, a, b, _ in per])
json.dump(res, open(f"{OUT}/overlap.json", "w"), indent=1); open(f"{OUT}/overlap.txt", "w").write("\n".join(lines))
