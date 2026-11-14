"""Worker for the (model,seed) queue. usage: run_queue.py WORKER NWORKERS [SEEDS] [MODELS]. Stops starting work at ~110 s of wall time."""
import os, sys, time, subprocess, json
w=int(sys.argv[1]); nw=int(sys.argv[2])
seeds=[int(s) for s in (sys.argv[3] if len(sys.argv)>3 else "1-15").replace("-"," ").split()] 
if len(sys.argv)>3 and "-" in sys.argv[3]: a,b=sys.argv[3].split("-"); seeds=list(range(int(a),int(b)+1))
models=((sys.argv[4] if len(sys.argv)>4 and sys.argv[4] else "canon,w0,gated,gnomem,crbm")).split(",")
jobs=[(m,s) for s in seeds for m in models]
t0=time.time(); R="/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
for m,s in jobs[w::nw]:
    if os.path.exists(f"{R}/experiments/signfix_rerun/seeds/{m}_s{s}/result.json"): continue
    mm,_,mk=m.partition("@")
    el=time.time()-t0
    if el>110: break
    env=dict(os.environ,MODEL=mm,MASK=mk,SEED=str(s),TIME_BUDGET_S=str(max(5,int(122-el))),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    p=subprocess.run(["python3",f"{R}/experiments/signfix_rerun/seed_run.py"],env=env,capture_output=True,text=True)
    line=[l for l in p.stdout.replace("\r","\n").split("\n") if l.startswith("[")]
    print(w,m,s,line[-1] if line else (p.stderr[-200:]),flush=True)
    if "ckpt" in (line[-1] if line else ""): break
