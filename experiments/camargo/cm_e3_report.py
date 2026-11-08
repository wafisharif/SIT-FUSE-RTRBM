import json, sys, numpy as np
sys.path.insert(0,'.')
import cm_analyze as A
r=json.load(open("e3.json")); M=lambda m,f,k:np.array(r[m][str(f)][k])
print("n splits",len(M("canon",0.05,"rf")))
for k in ["rf","lin"]:
    print(k)
    for m in r: print("  %-10s"%m,[round(float(M(m,f,k).mean()),3) for f in (0.01,0.05,0.2)])
for k in ["rf","lin"]:
  for f in (0.01,0.05,0.2):
    ps=[];lab=[]
    for b in A.LEARNED_BASES:
        c=A.contrast(M("canon",f,k),M(b,f,k)); ps.append(c[3]); lab.append((b,c))
    adj=A.holm(ps)
    tag="PRIMARY" if (k=="rf" and f==0.05) else "info"
    print(f"{tag} {k} f={f}:"," | ".join(f"{b} d={c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}] holm={a:.3f}" for (b,c),a in zip(lab,adj)))
    c=A.contrast(M("canon",f,k),M("statfeat",f,k)); print("    vs statfeat d=%+.3f p=%.3f"%(c[0],c[3]))
