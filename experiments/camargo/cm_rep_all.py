import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_rep_run as RR
budget = float(sys.argv[1]); t0 = time.time()
jobs = []
for seed in range(1, 11):
    for inp in ("P", "S"):
        jobs += [(inp, seed, "core"), (inp, seed, "h3")]
    jobs.append(("P", seed, "phase"))
fn = {"core": RR.stage_core, "h3": RR.stage_h3, "phase": RR.stage_phase}
pend = [j for j in jobs if not os.path.exists(RR.out(*j) + ".json")]
print(len(jobs) - len(pend), "/", len(jobs), "done", flush=True)
for j in pend:
    if time.time() - t0 > budget:
        print("budget reached"); break
    t1 = time.time()
    r = fn[j[2]](j[0], j[1])
    json.dump(r, open(RR.out(*j) + ".json.tmp", "w")); os.replace(RR.out(*j) + ".json.tmp", RR.out(*j) + ".json")
    print(j, round(time.time() - t1), "s", flush=True)
