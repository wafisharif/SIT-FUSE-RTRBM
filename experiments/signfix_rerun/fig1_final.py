"""Fig 1: training curves (10 seeds, mean +- SD) for Bernoulli / fixed-variance Gaussian / learned-variance Gaussian RTRBM, final protocol.
y-axis = fraction of total window variance left unexplained = train MSE / (T * sum of per-channel variance of the model's own scaled training data)."""
import json,glob,os,numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM")
T=20; files=sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy"))
def tot_var(seed,minmax):
    np.random.seed(seed); idx=np.random.permutation(len(files)); tr=[files[i] for i in idx[:70]]
    X=np.concatenate([np.load(f).astype(np.float32) for f in tr])
    if minmax: X=MinMaxScaler().fit_transform(X)
    else: X=(X-X.mean(0))/X.std(0).clip(1e-8)  # windows are overlapping frames; per-frame variance
    return float(X.var(0).sum())
fig,(ax,ax2)=plt.subplots(1,2,figsize=(10,4)); out={}
for name,lab,col,mm in (("gfix","Gaussian, fixed $\\sigma$=1","C3",False),("canon","Gaussian, learned $\\sigma$","C2",False)):
    curves=[];vals=[]
    for s in range(1,11):
        h=json.load(open(f"experiments/signfix_rerun/seeds/{name}_s{s}/h.json")); tv=tot_var(s,mm)
        curves.append(np.array(h["train"])/(T*tv)); 
    C=np.array(curves); m,sd=C.mean(0),C.std(0,ddof=1); ep=np.arange(1,31)
    ax.plot(ep,m,color=col,label=lab); ax.fill_between(ep,m-sd,m+sd,color=col,alpha=.2); out[name]=dict(final_mean=float(m[-1]),final_sd=float(sd[-1]),first_mean=float(m[0]))
ax.axvline(15.5,ls="--",color="k",lw=.8); ax.set_xlabel("epoch"); ax.set_ylabel("train MSE / total window variance"); ax.legend(); ax.set_ylim(bottom=0); ax.set_title("(a) training curves (10 seeds, mean $\\pm$ SD)\nBernoulli omitted: its MSE is measured on binary samples",fontsize=9)
R={}
for name in ("bern","gfix","canon"):
    R[name]=np.array([json.load(open(f"experiments/signfix_rerun/seeds/{name}_s{s}/result.json"))["r2_median"] for s in range(1,11)])
labs=["Bernoulli","Gaussian,\nfixed $\\sigma$","Gaussian,\nlearned $\\sigma$"]
ax2.bar(range(3),[R[k].mean() for k in R],yerr=[R[k].std(ddof=1) for k in R],color=["C0","C3","C2"],capsize=4)
for i,k in enumerate(R): ax2.scatter([i]*10,R[k],color="k",s=8,zorder=3)
ax2.set_xticks(range(3)); ax2.set_xticklabels(labs); ax2.set_ylabel("median per-channel test $R^2$"); ax2.set_title("(b) held-out reconstruction (10 seeds)",fontsize=9)
fig.tight_layout(); os.makedirs("experiments/signfix_rerun/final_figures",exist_ok=True); fig.savefig("experiments/signfix_rerun/final_figures/fig1_training_curves.png",dpi=200)
out["r2_median"]={k:[float(v.mean()),float(v.std(ddof=1))] for k,v in R.items()}
json.dump(out,open("experiments/signfix_rerun/final_figures/fig1_summary.json","w"),indent=1); print(out)
