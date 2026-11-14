"""Pre-registered analysis of the velocity-masked experiment (see notes/PREREGISTRATION_partial_observability.md).
Primary endpoints: probe qvel_last, speed, vel_change. Comparisons: canon-w0, gated-gnomem, crbm-w0. Holm over 9 tests.
Secondary (exploratory-labelled): test_mse, tv_sil, phase, reach probes. Also unmasked-vs-masked context."""
import json,glob,numpy as np
from scipy import stats
D="experiments/signfix_rerun/seeds/"
R={}
for f in glob.glob(D+"*/result.json"):
    r=json.load(open(f))
    if r["seed"]>=100: continue
    key=r["model"]+("@"+r["mask"] if r.get("mask") else "")
    R.setdefault(key,{})[r["seed"]]=r
M=["canon@vel","w0@vel","gated@vel","gnomem@vel","crbm@vel"]
print("n:",{m:len(R[m]) for m in M})
def v(r,k): return r["probe_r2"][k[6:]] if k.startswith("probe_") else r[k]
ALL=["probe_qvel_last","probe_speed","probe_vel_change","test_mse","tv_sil","probe_phase","probe_reach_mean","probe_reach_trend","probe_vel_dir"]
print(f"{'metric':18}"+"".join(f"{m:>18}" for m in M))
for k in ALL:
    print(f"{k:18}"+"".join(f"{np.mean([v(r,k) for r in R[m].values()]):10.3f}±{np.std([v(r,k) for r in R[m].values()],ddof=1):5.3f}" for m in M))
def paired(a,b,k):
    ss=sorted(set(R[a])&set(R[b])); x=np.array([v(R[a][s],k) for s in ss]); y=np.array([v(R[b][s],k) for s in ss]); d=x-y
    p=stats.ttest_rel(x,y).pvalue
    try: w=stats.wilcoxon(x,y).pvalue
    except Exception: w=np.nan
    rng=np.random.RandomState(0); bs=[rng.choice(d,len(d)).mean() for _ in range(5000)]
    return len(ss),d.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5),p,w,d.mean()/d.std(ddof=1)
COMPS=[("canon@vel","w0@vel"),("gated@vel","gnomem@vel"),("crbm@vel","w0@vel")]
PRIM=ALL[:3]; rows=[]
for a,b in COMPS:
    for k in ALL: rows.append((a,b,k,k in PRIM)+paired(a,b,k))
pp=[r[8] for r in rows if r[3]]; order=np.argsort(pp); m=len(pp); adj={}; prev=0
for rank,i in enumerate(order): prev=max(prev,min(1,(m-rank)*pp[i])); adj[i]=prev
i=0
print("\n(A - B); PRIMARY rows are Holm-corrected over 9 tests")
for r in rows:
    a,b,k,pr,n,md,lo,hi,p,w,dz=r
    h=""
    if pr: h=f"holm={adj[i]:.4f}{' *' if adj[i]<.05 else ''}"; i+=1
    print(f"{'P' if pr else 'x'} {a:10}-{b:10} {k:18} n={n} d={md:+.4f} CI[{lo:+.4f},{hi:+.4f}] p={p:.4f} w={w:.4f} dz={dz:+.2f} {h}")
# context: full vs masked
print("\ncontext: unmasked vs masked qvel-related probes (canon)")
for k in ["probe_speed","probe_vel_change"]:
    print(k, "full",np.mean([v(r,k) for r in R["canon"].values()]) if "canon" in R else None,"masked",np.mean([v(r,k) for r in R["canon@vel"].values()]))
json.dump([[str(x) if isinstance(x,str) else float(x) for x in r] for r in rows],open("experiments/signfix_rerun/masked_stats.json","w"))
