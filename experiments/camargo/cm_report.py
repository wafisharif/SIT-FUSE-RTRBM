import json, sys, numpy as np
sys.path.insert(0,'.')
import cm_analyze as A
inp=sys.argv[1]
d=json.load(open(f"metrics_{inp}.json"))
models=A.RBMS+A.BASES
def col(m,k): return np.array([d[f"{m}|{s}"][k] for s in range(1,11) if f"{m}|{s}" in d])
print("n rows",len(d))
for k in ["lin","rf","speed_r2","speed_rho","incline_rho","incline_rho_within","height_rho","height_rho_within","t_lin","t_rf"]:
    print(k, {m:round(float(col(m,k).mean()),3) for m in models})
# H1: best RBM by rf mean, 12 contrasts Holm
for pk in ["rf","lin"]:
    ps=[];lab=[]
    for r in A.RBMS:
        for b in A.LEARNED_BASES:
            c=A.contrast(col(r,pk),col(b,pk)); ps.append(c[3]); lab.append((r,b,c))
    adj=A.holm(ps)
    print("H1",pk)
    for l,a in zip(lab,adj): print(" ",l[0],"vs",l[1],"d=%.3f [%.3f,%.3f] p=%.4f holm=%.4f"%(*l[2][:3],l[2][3],a))
    for b in ["statfeat"]:
        for r in A.RBMS:
            c=A.contrast(col(r,pk),col(b,pk)); print("  (info)",r,"vs statfeat d=%.3f p=%.4f"%(c[0],c[3]))
# H2
for k in ["speed_r2","incline_rho_within","height_rho_within"]:
    best=max(A.RBMS,key=lambda r:col(r,k).mean()); bb=max(A.LEARNED_BASES,key=lambda b:col(b,k).mean())
    print("H2",k,"bestRBM",best,"bestbase",bb,"contrasts:",[ (b,)+tuple(round(x,4) for x in A.contrast(col(best,k),col(b,k))) for b in A.LEARNED_BASES])
# H4
for k in ["lin","rf","t_lin","t_rf"]:
    print("H4",k,[round(x,4) for x in A.contrast(col("canon_wp1",k),col("w0",k))])
