"""Run a job file 2-at-a-time inside one tool call. usage: rv_pool.py JOBFILE  (env POOL_BUDGET_S, default 270).
Each line: ENV=VAL ... SCRIPT.py. A job is 'done' when its result.json exists. Jobs are resumable (per-epoch checkpoints)."""
import sys, subprocess, time, os
jobs = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
t0 = time.time(); running = []; budget = int(os.environ.get("POOL_BUDGET_S", "270"))
ENV0 = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
def parse(j):
    e, sc = {}, None
    for p in j.split():
        if "=" in p and not p.endswith(".py"): k, v = p.split("=", 1); e[k] = v
        else: sc = p
    return e, sc
def path(j):
    e, sc = parse(j); suf = e.get("OUTSUF", "")
    if sc.endswith("rv_gait_train.py"):
        c = "c1" if e.get("DATASET", "imu_full") == "imu_full" else "c2"; return f"experiments/tmlr_review/runs/{c}/{e['MODEL']}_s{e['SEED']}{suf}/result.json"
    if sc.endswith("rv_reach_train.py"): return f"experiments/tmlr_review/runs/reach/{e['MODEL']}_s{e['SEED']}{suf}/result.json"
    raise SystemExit("unknown script " + sc)
def launch(j):
    e, sc = parse(j); env = dict(ENV0); env.update(e); el = time.time() - t0
    env["TIME_BUDGET_S"] = str(max(5, int(budget - el - 25)))
    os.makedirs("experiments/tmlr_review/logs", exist_ok=True); lf = open(f"experiments/tmlr_review/logs/{abs(hash(j)) % 10**9}.log", "w+")
    pr = subprocess.Popen(["python3", sc], env=env, stdout=lf, stderr=subprocess.STDOUT, text=True); pr._lf = lf
    return pr, j
queue = [j for j in jobs if not os.path.exists(path(j))]
print("pending jobs:", len(queue), "of", len(jobs), flush=True)
while queue or running:
    while queue and len(running) < 2 and time.time() - t0 < budget - 40:
        running.append(launch(queue.pop(0)))
    if not running: break
    for pr, j in list(running):
        if pr.poll() is not None:
            pr._lf.seek(0); out = pr._lf.read().replace("\r", "\n").split("\n"); pr._lf.close(); line = [l for l in out if l.startswith("[") or l.startswith("ALREADY") or "Error" in l]
            print(j[:100], "=>", (line[-1] if line else out[-3:])[:200], flush=True); running.remove((pr, j))
    if time.time() - t0 > budget + 5:
        for pr, j in running: pr.kill(); print(j[:70], "=> KILLED at hard deadline (resumable)", flush=True)
        running = []; break
    time.sleep(1)
print("JOBS_NOT_STARTED", len(queue), "| elapsed", int(time.time() - t0), "s")
