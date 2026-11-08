import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SEEDS = list(range(1, 11))
BASE_ALL = ["canon", "canon_wp1", "w0", "statfeat", "pca_frame", "pca_win", "mlp_ae", "gru_ae"]
H3 = ["canon", "pca_win", "mlp_ae", "gru_ae", "ctrl"]


def jobs(stage):
    if stage == "P_all":
        return [(m, s, "P", "all") for s in SEEDS for m in BASE_ALL]
    if stage == "P_lt":
        return [(m, s, "P", "lt") for s in SEEDS for m in H3]
    if stage == "S_lt":
        return [(m, s, "S", "lt") for s in SEEDS for m in H3]
    if stage == "S_all":
        return [(m, s, "S", "all") for s in SEEDS for m in BASE_ALL]
    if stage == "pilot":
        return [("canon", 11, "P", "all", lr, f"_lr{lr}v2") for lr in (0.1, 0.3, 1.0)]
    if stage == "pilot_pred":
        return [("wp1_pred", 11, "P", "all", 0.3, f"_lam{l}") for l in (0, 0.3, 1, 3, 10, 30)]
    if stage == "vel":
        return [(m, s, inp, "all") for inp in ("V14", "V14s", "V7") for s in SEEDS for m in ("canon_wp1", "w0")]
    if stage == "vel2":
        return [(m, s, inp, "all") for inp in ("V1", "V3") for s in SEEDS for m in ("canon_wp1", "w0")]
    if stage == "pred":
        return [(m, s, "P", "all") for s in SEEDS for m in ("wp1_pred", "w0_pred")]
    raise ValueError(stage)


def worker(args):
    import cm_run
    job, deadline = args
    if len(job) == 4:
        m, s, inp, tr = job
        return job, cm_run.run_job(m, s, inp, tr, deadline)
    m, s, inp, tr, lr, tag = job
    if "_lam" in tag:
        cm_run.LAM_OVERRIDE = float(tag.split("_lam")[1])
    return job, cm_run.run_job(m, s, inp, tr, deadline, lr_override=lr, tag=tag)


if __name__ == "__main__":
    stage, budget = sys.argv[1], float(sys.argv[2])
    deadline = time.time() + budget
    js = jobs(stage)
    import cm_run
    pend = [j for j in js if not os.path.exists(f"{cm_run.ROOT}/{j[2]}_{j[3]}/{j[0]}_s{j[1]}{j[5] if len(j) > 4 else ''}/done.json")]
    print(f"{stage}: {len(js) - len(pend)}/{len(js)} done, {len(pend)} pending", flush=True)
    with mp.get_context("spawn").Pool(2) as pool:
        for job, st in pool.imap_unordered(worker, [(j, deadline) for j in pend[:int(os.environ.get("NJ", "6"))]]):
            print(job, st, flush=True)
