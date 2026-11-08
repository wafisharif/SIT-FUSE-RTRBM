import json,numpy as np,sys
sys.path.insert(0,'.'); import cm_analyze as A
AL=.05/8
def dec(ps,cs): 
    adj=A.holm(ps); return adj
LB=A.LEARNED_BASES
print("alpha per hypothesis",AL)
# H9S
r=json.load(open("e3_S.json")); M=lambda m,f,k:np.array(r[m][str(f)][k])
print("H9S RF 5%:",{m:round(float(M(m,0.05,'rf').mean()),3) for m in r})
c=[A.contrast(M("canon",0.05,"rf"),M(b,0.05,"rf")) for b in LB]; adj=A.holm([x[3] for x in c])
print("  ",[f"{b} d={x[0]:+.3f} holm={a:.4f}" for b,x,a in zip(LB,c,adj)],"=>","SUPPORTED" if all(a<AL and x[0]>0 for x,a in zip(c,adj)) else "NOT SUPPORTED")
for f in (0.01,0.2):
    c=[A.contrast(M("canon",f,"rf"),M(b,f,"rf")) for b in LB]; print("   info RF",f,[round(x[0],3) for x in c])
# H11S/H12S
r=json.load(open("e45_S.json")); n=len(r); g=lambda k,p:np.array([r[str(s)][k][p] for s in range(1,n+1)])
ps=[];lab=[]
for p in ("rf","lin"):
    for b in ("raw_statfeat","raw_canon"):
        c=A.contrast(g("concat",p),g(b,p)); ps.append(c[3]); lab.append((p,b,c))
adj=A.holm(ps)
print("H11S:",[f"{p} concat-{b[4:]} d={c[0]:+.3f} holm={a:.4f}" for (p,b,c),a in zip(lab,adj)],"=>","SUPPORTED" if all(a<AL and c[2]>0 or False for (p,b,c),a in zip(lab,adj)) and all(c[0]>0 for _,_,c in lab) else "NOT SUPPORTED")
print("   concat/canon/statfeat RF",[round(float(g(k,'rf').mean()),3) for k in ('concat','raw_canon','raw_statfeat')],"lin",[round(float(g(k,'lin').mean()),3) for k in ('concat','raw_canon','raw_statfeat')])
c=[A.contrast(g("sn_canon","rf"),g("sn_"+b,"rf")) for b in LB]; adj=A.holm([x[3] for x in c]); cb=A.contrast(g("sn_canon","rf"),g("raw_canon","rf"))
print("H12S a:",[f"{b} d={x[0]:+.3f} holm={a:.4f}" for b,x,a in zip(LB,c,adj)],"b: d=%+.3f p=%.4f"%(cb[0],cb[3]),"=>","SUPPORTED" if all(a<AL and x[0]>0 for x,a in zip(c,adj)) and cb[0]>0 and cb[3]<AL else "NOT SUPPORTED")
# F5-S
r=json.load(open("f5_S.json"))
G={"H13S ARI":lambda m:np.array([r[str(s)][m]["ari"] for s in range(1,11)]),"H14S direction":lambda m:np.array([r[str(s)][m]["dir"] for s in range(1,11)]),"H17S lg speed":lambda m:np.array([r[str(s)][m]["lspeed"] for s in range(1,11)])}
for h,gf in G.items():
    c=[A.contrast(gf("canon"),gf(b)) for b in LB]; adj=A.holm([x[3] for x in c])
    print(h,"canon %.3f"%gf("canon").mean(),{b:round(float(gf(b).mean()),3) for b in LB+["statfeat"]},[f"{b} d={x[0]:+.3f} holm={a:.4f}" for b,x,a in zip(LB,c,adj)],"=>","SUPPORTED" if all(a<AL and x[0]>0 for x,a in zip(c,adj)) else "NOT SUPPORTED")
print("   (info) CKA stability S:",{m:round(float(np.mean(r['cka'][m])),3) for m in r['cka']})
# H19
ps=[];lab=[]
for inp in "PS":
    r=json.load(open(f"g6_h19_{inp}.json")); gg=lambda k,p:np.array([r[str(s)][k][p] for s in range(1,11)])
    for p in ("rf","lin"):
        c=A.contrast(gg("ms",p),gg("m",p)); ps.append(c[3]); lab.append((inp,p,c,gg("m",p).mean(),gg("ms",p).mean()))
adj=A.holm(ps)
print("H19:",[f"{i}/{p}: m={a:.3f} ms={b:.3f} d={c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}] holm={h:.4f}" for (i,p,c,a,b),h in zip(lab,adj)],"=>","SUPPORTED" if all(h<AL and c[0]>0 for (i,p,c,a,b),h in zip(lab,adj)) else "NOT SUPPORTED")
# H20
ps=[];out={}
for inp in "PS":
    r=json.load(open(f"g6_h20_{inp}.json")); gg=lambda m:np.array([r[str(s)][m] for s in range(1,11)])
    c=A.contrast(gg("canon_wp1"),gg("w0")); ps.append(c[3]); out[inp]=(c,{m:round(float(gg(m).mean()),3) for m in ("canon_wp1","w0","canon","ar5","pca_win")})
adj=A.holm(ps)
for (inp,(c,d)),a in zip(out.items(),adj): print("H20",inp,d,"wp1-w0 d=%+.3f holm=%.4f"%(c[0],a))
