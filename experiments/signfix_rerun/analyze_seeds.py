"""Paired statistics over seeds. Primary endpoints pre-registered: test_mse (lower=better), probe_r2 (reach_trend, phase), tv_sil (secondary)."""
import json,glob,os,sys,numpy as np
from scipy import stats
D="experiments/signfix_rerun/seeds/"
R={}; DIV={}
for f in glob.glob(D+"*/result.json"):
    r=json.load(open(f))
    if r["seed"]>=100: continue
    if r.get("mask"): continue  # masked runs analysed in analyze_masked.py
    if r.get("diverged"): DIV.setdefault(r["model"],[]).append(r["seed"]); continue
    R.setdefault(r["model"],{})[r["seed"]]=r
models=[m for m in ["canon","w0","gated","gnomem","crbm","canon_wp1","legacy","crbm01","fullc","bern","gfix"] if m in R]
print("diverged runs:",{k:sorted(v) for k,v in DIV.items()})
def val(r,k):
    if k.startswith("probe_"): return r["probe_r2"][k[6:]]
    if k.startswith("r2_"): return r["r2_groups"][k[3:]] if k[3:] in r["r2_groups"] else r[k]
    return r[k]
METRICS=["train_mse_final","test_mse","val_mse_final","r2_median","r2_qpos","r2_qvel","r2_tip","r2_reach","r2_act","probe_phase","probe_reach_mean","probe_reach_trend","probe_speed","probe_vel_change","tv_sil","te_sil","tv_ent","pc1","nmi_phase","sigma_mean"]
def seeds_common(ms): 
    s=set.intersection(*[set(R[m]) for m in ms]); return sorted(s)
print("n per model:",{m:len(R[m]) for m in models})
S=seeds_common(models[:5]); print("common seeds:",S)
print("\n== mean ± SD across seeds ==")
print(f"{'metric':18}"+"".join(f"{m:>16}" for m in models))
for k in METRICS:
    print(f"{k:18}"+"".join(f"{np.mean([val(R[m][s],k) for s in R[m]]):9.3f}±{np.std([val(R[m][s],k) for s in R[m]],ddof=1) if len(R[m])>1 else 0:5.3f}" for m in models))
def paired(a,b,k,seeds):
    x=np.array([val(R[a][s],k) for s in seeds]); y=np.array([val(R[b][s],k) for s in seeds]); d=x-y
    t,p=stats.ttest_rel(x,y); 
    try: w=stats.wilcoxon(x,y).pvalue
    except Exception: w=np.nan
    dz=d.mean()/d.std(ddof=1) if d.std(ddof=1)>0 else np.nan
    rng=np.random.RandomState(0); bs=[rng.choice(d,len(d)).mean() for _ in range(5000)]
    return d.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5),p,w,dz
PRIMARY=["test_mse","probe_reach_trend","probe_phase","probe_vel_change","probe_speed","r2_median","tv_sil"]
COMPS=[("w0","canon"),("gated","canon"),("gnomem","canon"),("crbm","canon"),("gated","gnomem"),("gated","w0"),("crbm","w0"),("canon_wp1","canon"),("legacy","canon"),("crbm01","crbm"),("fullc","w0"),("fullc","crbm"),("canon","gfix"),("canon","bern"),("gfix","bern")]
print("\n== paired comparisons (A - B), 95% bootstrap CI, paired-t p, Wilcoxon p, Holm-adjusted t-p within comparison family ==")
allp=[]
rows=[]
for a,b in COMPS:
    if a not in R or b not in R: continue
    ss=sorted(set(R[a])&set(R[b]))
    if len(ss)<3: continue
    for k in PRIMARY:
        md,lo,hi,p,w,dz=paired(a,b,k,ss); rows.append((a,b,k,len(ss),md,lo,hi,p,w,dz)); allp.append(p)
# Holm over all
order=np.argsort(allp); m=len(allp); adj=np.empty(m); prev=0
for rank,i in enumerate(order): prev=max(prev,min(1,(m-rank)*allp[i])); adj[i]=prev
for (a,b,k,n,md,lo,hi,p,w,dz),pa in zip(rows,adj):
    print(f"{a:6} - {b:6} {k:18} n={n:2d} d={md:+9.4f} CI[{lo:+8.4f},{hi:+8.4f}] p={p:.4f} wilcox={w:.4f} dz={dz:+.2f} holm={pa:.4f}{' *' if pa<0.05 else ''}")
json.dump({"rows":[list(map(lambda z: float(z) if not isinstance(z,str) else z, r)) if False else [str(x) if isinstance(x,str) else float(x) for x in r] for r in rows]},open("experiments/signfix_rerun/seed_stats.json","w"))
