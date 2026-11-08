import sys, json, numpy as np
sys.path.insert(0,'.')
import cm_analyze as A
INP=sys.argv[1] if len(sys.argv)>1 else "P"
R=f"runs/{INP}_lt"
sc={"fe":("canon","fe"),"pe":("canon","pe"),"re":("canon","re"),"pca_win":("pca_win","err"),"mlp_ae":("mlp_ae","err"),"gru_ae":("gru_ae","err"),
    "ar5":("ctrl","ar5"),"mahal_frame":("ctrl","mahal_frame"),"mahal_diff":("ctrl","mahal_diff")}
res={k:{"all":[],"ramp":[],"stair":[]} for k in sc}; dose={k:{"ramp":[],"stair":[]} for k in sc}
for s in range(1,11):
    df,tr,te=A.split_info(s,INP)
    st=df.steady.values; mode=df["mode"].values
    neg=te&st&(mode==1)
    for k,(m,f) in sc.items():
        x=np.load(f"{R}/{m}_s{s}/{f}.npy")
        for nm,sel in (("all",(mode>=2)),("ramp",mode==2),("stair",mode==3)):
            pos=te&st&sel
            res[k][nm].append(A.auroc(x[neg],x[pos]))
        for nm,mm,col in (("ramp",2,"incline"),("stair",3,"height")):
            lv=sorted(set(df[col].values[te&st&(mode==mm)]))
            ys=[];
            for l in lv:
                pos=te&st&(mode==mm)&(df[col].values==l)
                if pos.sum()>20: ys.append(A.auroc(x[neg],x[pos]))
            # Spearman between index and AUROC
            if len(ys)>=3:
                from scipy.stats import spearmanr
                dose[k][nm].append(spearmanr(range(len(ys)),ys)[0])
M=lambda k,n:np.array(res[k][n])
print("AUROC (higher score = novel), mean over 10 splits")
for k in sc: print(f"{k:12s}", {n:round(float(M(k,n).mean()),3) for n in("all","ramp","stair")}, " dose rho(ramp,stair):",[round(float(np.mean(dose[k][n])),2) if dose[k][n] else None for n in("ramp","stair")])
print("H3 contrasts fe vs baselines (all-novel AUROC)")
ps=[];lab=[]
for b in ["ar5","mahal_diff","pca_win"]:
    c=A.contrast(M("fe","all"),M(b,"all")); ps.append(c[3]); lab.append((b,c))
adj=A.holm(ps)
for (b,c),a in zip(lab,adj): print(f"  fe vs {b}: d={c[0]:.3f} [{c[1]:.3f},{c[2]:.3f}] p={c[3]:.4f} holm={a:.4f}")
print("other contrasts: ")
for b in ["mahal_frame","mlp_ae","gru_ae","re","pe"]:
    c=A.contrast(M("fe","all"),M(b,"all")); print(f"  fe vs {b}: d={c[0]:.3f} p={c[3]:.4f}")
print("per-seed fe all:",np.round(M("fe","all"),3))
json.dump({k:{n:list(map(float,v)) for n,v in d.items()} for k,d in res.items()},open(f"h3_auroc_{INP}.json","w"))
