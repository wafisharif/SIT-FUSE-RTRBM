"""Analysis 1: longer sequences. Window length sweep T in {30,60,120,240} frames (0.5/1/2/4 s at 60 Hz).
Question: does recurrence (canon_wp1 vs w0) or any RBM-vs-baseline gap change with window length?
Same pre-registered protocol as the T=30 study; T=30 results are reused from runs/P_all (not re-run).
Usage: python3 cm_longseq.py run T budget_s [seeds]   |   python3 cm_longseq.py report
"""
import functools, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODELS = ["canon", "canon_wp1", "w0", "statfeat", "pca_win", "gru_ae"]
TS = [60, 120, 240]


def setup(T):
    import camargo_data as C
    import cm_split as S
    C.T = T
    C.build_all = functools.partial(C.build_all.func if isinstance(C.build_all, functools.partial) else C.build_all,
                                    cache=f"/tmp/camargo_win_T{T}.npz")
    S._CACHE.clear()
    S.capped = functools.partial(S.capped, cap=int(round(400 * 30 / T)))  # constant training frames (prereg 2)
    import cm_run
    cm_run.T = T
    return cm_run


def _w(a):
    T, s, m, dl = a
    cm_run = setup(T)
    return T, s, m, cm_run.run_job(m, s, "P", "all", dl, tag=f"_L{T}")


def queue(budget, seeds=range(1, 7)):
    import multiprocessing as mp
    dl = time.time() + budget
    jobs = [(T, s, m, dl) for T in TS for s in seeds for m in MODELS
            if not os.path.exists(f"{HERE}/runs/P_all/{m}_s{s}_L{T}/done.json")]
    print(len(jobs), "pending", flush=True)
    with mp.get_context("spawn").Pool(2) as p:
        for r in p.imap_unordered(_w, jobs[:int(os.environ.get("NJ", "4"))]):
            print(r, flush=True)


def prebuild(T):
    setup(T)
    import cm_split as S
    S.global_data()
    print("built", T)


def run(T, budget, seeds):
    cm_run = setup(T)
    t0 = time.time()
    for s in seeds:
        for m in MODELS:
            left = budget - (time.time() - t0)
            if left <= 5:
                return
            st = cm_run.run_job(m, s, "P", "all", time.time() + left, tag=f"_L{T}")
            print(T, s, m, st, flush=True)


def report(budget=160):
    import cm_analyze as A
    t0 = time.time()
    P = f"{HERE}/longseq_metrics.json"
    out = json.load(open(P)) if os.path.exists(P) else {}
    for T in [30] + TS:
        if T != 30:
            setup(T)
        for s in range(1, 11 if T == 30 else 7):
            df = None
            for m in MODELS:
                key = f"{T}|{m}|{s}"
                tag = "" if T == 30 else f"_L{T}"
                p = f"{A.ROOT}/P_all/{m}_s{s}{tag}"
                if key in out or not os.path.exists(p + "/done.json"):
                    continue
                if time.time() - t0 > budget:
                    json.dump(out, open(P, "w")); print("partial", len(out)); return
                if df is None:
                    df, tr, te = A.split_info(s, "P")
                E = np.load(p + "/emb.npy").astype(np.float32)
                out[key] = {**A.h1_probe(E, df, tr, te), **A.h4_probe(E, df, tr, te),
                            "n_steady_te": int((te & df.steady.values).sum()), "n_trans_te": int((te & df.trans.values).sum())}
    json.dump(out, open(P, "w")); print("complete", len(out))


if __name__ == "__main__":
    if sys.argv[1] == "queue":
        queue(float(sys.argv[2]))
    elif sys.argv[1] == "prebuild":
        prebuild(int(sys.argv[2]))
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]), float(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(range(1, 11)))
    else:
        report()
