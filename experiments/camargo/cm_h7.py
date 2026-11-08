import json, sys, numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
sys.path.insert(0,'.')
import cm_analyze as A
TARGETS={"incline":(2,[1,2,5,6],[3,4]),"height":(3,[1,4],[2,3])}
models=A.RBMS+A.BASES
res={m:{t:[] for t in TARGETS} for m in models}
for s in range(1,11):
    df,tr,te=A.split_info(s,"P")
    for m in models:
        E=A.emb("P","all",m,s)
        for t,(mode,trl,tel) in TARGETS.items():
            rr=[]
            for d in (1,0):
                base=(df["mode"].values==mode)&df.steady.values&(df.direction.values==d)
                lv=df[t].values
                a=tr&base&np.isin(lv,trl); b=te&base&np.isin(lv,tel)
                A1,B1=A.Zs(E[a],E[b])
                p=Ridge(alpha=10.0).fit(A1,lv[a].astype(float)).predict(B1)
                rr.append(stats.spearmanr(p,lv[b])[0])
            res[m][t].append(float(np.nanmean(rr)))
M=lambda m,t:np.array(res[m][t])
print({t:{m:round(M(m,t).mean(),3) for m in models} for t in TARGETS})
ps=[];info=[]
for t in TARGETS:
    best=max(A.RBMS,key=lambda r:M(r,t).mean()); bb=max(A.LEARNED_BASES,key=lambda b:M(b,t).mean())
    c=A.contrast(M(best,t),M(bb,t)); ps.append(c[3]); info.append((t,best,bb,c))
    cs=A.contrast(M(best,t),M("statfeat",t)); print("  info vs statfeat",t,[round(x,4) for x in cs])
for (t,b,bb,c),a in zip(info,A.holm(ps)): print(f"H7 {t}: {b} vs {bb} d={c[0]:.3f} [{c[1]:.3f},{c[2]:.3f}] p={c[3]:.4f} holm={a:.4f}")
json.dump(res,open("h7.json","w"))
