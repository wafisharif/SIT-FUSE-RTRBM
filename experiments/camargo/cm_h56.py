import json, sys, numpy as np
sys.path.insert(0,'.')
import cm_analyze as A
d=json.load(open("longseq_metrics.json"))
def col(T,m,k,n=6): return np.array([d[f"{T}|{m}|{s}"][k] for s in range(1,n+1)])
Ts=[30,60,120,240]
print("mean over splits 1-6 (T=30 also restricted to 1-6 for like-for-like)")
for k in ["rf","lin","t_rf","t_lin"]:
    print(k); 
    for m in ["canon","canon_wp1","w0","statfeat","pca_win","gru_ae"]:
        print("  %-10s"%m,[round(float(col(T,m,k).mean()),3) for T in Ts])
print("n steady test windows / trans (mean):",{T:(round(np.mean([d[f'{T}|canon|{s}']['n_steady_te'] for s in range(1,7)])),round(np.mean([d[f'{T}|canon|{s}']['n_trans_te'] for s in range(1,7)]))) for T in [60,120,240]})
# H5
ps=[];lab=[]
for T in [60,120,240]:
    for k in ["rf","lin"]:
        c=A.contrast(col(T,"canon_wp1",k),col(T,"w0",k)); ps.append(c[3]); lab.append((T,k,c))
adj=A.holm(ps)
print("H5 canon_wp1 - w0 (H1 balanced acc)")
for (T,k,c),a in zip(lab,adj): print(f"  T={T} {k}: d={c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}] p={c[3]:.4f} holm={a:.4f}")
for k in ["rf","lin"]:
    diff=lambda T:col(T,"canon_wp1",k)-col(T,"w0",k)
    print("  slope check",k,"d240-d60=%.3f"%(diff(240).mean()-diff(60).mean()), A.contrast(diff(240),diff(60))[3])
print("secondary transition probe wp1-w0:",{ (T,k):round(float((col(T,'canon_wp1',k)-col(T,'w0',k)).mean()),3) for T in [60,120,240] for k in ['t_rf','t_lin']})
# H6
ps=[];lab=[]
for T in [60,120,240]:
    for b in ["pca_win","gru_ae"]:
        c=A.contrast(col(T,"canon","rf"),col(T,b,"rf")); ps.append(c[3]); lab.append((T,b,c))
adj=A.holm(ps)
print("H6 canon - baseline (RF)")
for (T,b,c),a in zip(lab,adj): print(f"  T={T} vs {b}: d={c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}] p={c[3]:.4f} holm={a:.4f}")
for T in [60,120,240]:
    c=A.contrast(col(T,"canon","rf"),col(T,"statfeat","rf")); print(f"  info T={T} vs statfeat d={c[0]:+.3f} p={c[3]:.4f}")
