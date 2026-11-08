import sys, json, numpy as np
sys.path.insert(0,'.')
import cm_analyze as A
R="runs/P_lt"
sc={"fe":("canon","fe"),"mlp_ae":("mlp_ae","err"),"gru_ae":("gru_ae","err"),"mahal_frame":("ctrl","mahal_frame"),
    "pca_win":("pca_win","err"),"ar5":("ctrl","ar5"),"re":("canon","re"),"pe":("canon","pe"),"mahal_diff":("ctrl","mahal_diff")}
res={k:{"ramp1":[],"stair1":[],"ramp2":[],"stair2":[]} for k in sc}; ns={"ramp1":[],"stair1":[]}
for s in range(1,11):
    df,tr,te=A.split_info(s,"P"); st=df.steady.values; mode=df["mode"].values
    neg=te&st&(mode==1)
    sets={"ramp1":te&st&(mode==2)&(df.incline.values==1),"stair1":te&st&(mode==3)&(df.height.values==1),
          "ramp2":te&st&(mode==2)&(df.incline.values==2),"stair2":te&st&(mode==3)&(df.height.values==2)}
    ns["ramp1"].append(int(sets["ramp1"].sum())); ns["stair1"].append(int(sets["stair1"].sum()))
    for k,(m,f) in sc.items():
        x=np.load(f"{R}/{m}_s{s}/{f}.npy")
        for nm,pos in sets.items(): res[k][nm].append(A.auroc(x[neg],x[pos]))
M=lambda k,n:np.array(res[k][n])
print("n novel windows per split (mean)",{k:round(np.mean(v)) for k,v in ns.items()})
for n in ["ramp1","stair1","ramp2","stair2"]: print(n,{k:round(float(M(k,n).mean()),3) for k in sc})
ps=[];lab=[]
for t in ["ramp1","stair1"]:
    for b in ["mlp_ae","gru_ae","mahal_frame"]:
        c=A.contrast(M("fe",t),M(b,t)); ps.append(c[3]); lab.append((t,b,c))
for (t,b,c),a in zip(lab,A.holm(ps)): print(f"H8 {t}: fe vs {b} d={c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}] p={c[3]:.4f} holm={a:.4f}")
for t in ["ramp1","stair1"]:
    for b in ["pca_win","ar5","mahal_diff"]:
        c=A.contrast(M("fe",t),M(b,t)); print(f"  info {t} fe vs {b} d={c[0]:+.3f} p={c[3]:.4f}")
json.dump(res,open("e1.json","w"))
