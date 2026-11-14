"""Run a list of jobs 2-at-a-time within one tool call (~150 s wall). usage: pool.py JOBFILE  (one job per line: ENV=VAL ... SCRIPT)
Jobs whose result.json already exists exit immediately inside the script. Prints the last line of each job."""
import sys, subprocess, time, os
jobs = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
t0 = time.time(); running = []; budget = int(os.environ.get("POOL_BUDGET_S", "150"))
ENV0 = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
def launch(j):
    parts = j.split(); env = dict(ENV0); script = None
    for p in parts:
        if "=" in p and not p.endswith(".py"): k, v = p.split("=", 1); env[k] = v
        else: script = p
    el = time.time() - t0
    env["TIME_BUDGET_S"] = str(max(5, int(budget - el - 58)))
    return subprocess.Popen(["python3", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), j
def done(j):
    e = dict(x.split("=", 1) for x in j.split() if "=" in x and not x.endswith(".py"))
    sc = [x for x in j.split() if x.endswith(".py")][0]
    suf = e.get("OUTSUF", "")
    if sc.endswith("synth_run.py"): path = f"experiments/signfix_rerun/synth/{e['MODEL']}_n{float(e['NOISE'])}_s{e['SEED']}{suf}/result.json"
    elif sc.endswith("seed_run.py"): path = f"experiments/signfix_rerun/seeds/{e['MODEL']}{'@'+e['MASK'] if e.get('MASK') else ''}_s{e['SEED']}{suf}/result.json"
    elif sc.endswith("baseline_run.py"):
        ds = e.get("DATASET", "real"); tag = f"{e['MODEL']}_s{e['SEED']}" if ds == "real" else f"{e['MODEL']}_n{float(e.get('NOISE','0.2'))}_s{e['SEED']}"
        path = f"experiments/signfix_rerun/baselines/{ds}/{tag}{suf}/result.json"
    elif sc.endswith("predH_run.py"): path = f"experiments/signfix_rerun/predH/{e['MODEL']}_s{e['SEED']}{suf}/result.json"
    elif sc.endswith("imu_run.py"): path = f"experiments/signfix_rerun/{'imu' if e.get('DATASET', 'imu_full') == 'imu_full' else 'imu_bai'}/{e['MODEL']}_s{e['SEED']}{suf}/result.json"
    elif sc.endswith("explore_nlprobe.py"): path = f"experiments/signfix_rerun/explore/nl/{e['ENC']}_s{e['SEED']}.json"
    elif sc.endswith("sf_head_temporal.py"): path = f"experiments/signfix_rerun/sitfuse_temporal/{e['ENC']}_s{e['SEED']}/result.json"
    elif sc.endswith("sf_head.py"): path = f"experiments/signfix_rerun/sitfuse/{e['ENC']}_s{e['SEED']}/result.json"
    else: return False
    return os.path.exists(path)
queue = [j for j in jobs if not done(j)]
print("pending jobs:", len(queue), "of", len(jobs), flush=True)
while queue or running:
    while queue and len(running) < 2 and time.time() - t0 < budget - 60:
        running.append(launch(queue.pop(0)))
    if not running: break
    for pr, j in list(running):
        if pr.poll() is not None:
            out = pr.stdout.read().replace("\r", "\n").split("\n"); line = [l for l in out if l.startswith("[") or l.startswith("ALREADY") or "Error" in l]
            print(j[:90], "=>", (line[-1] if line else out[-3:])[:230] if line else out[-3:], flush=True); running.remove((pr, j))
    if time.time() - t0 > budget + 12:
        for pr, j in running: pr.kill(); print(j[:60], '=> KILLED at hard deadline (resumable)', flush=True)
        running = []; break
    time.sleep(1)
left = len(queue)
print("JOBS_NOT_STARTED", left)
