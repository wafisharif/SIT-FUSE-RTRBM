import os, json, os, sys, numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0,'.')
import cm_analyze as A
INP=os.environ.get("INP","P")
OUT=f"f5_{INP}.json"
res=json.load(open(OUT)) if os.path.exists(OUT) else {}
MODELS=["canon","canon_wp1","w0","statfeat","pca_frame","pca_win","mlp_ae","gru_ae"]
def cka(X,Y):
    X=X-X.mean(0); Y=Y-Y.mean(0)
    return float(np.linalg.norm(Y.T@X,'fro')**2/(np.linalg.norm(X.T@X,'fro')*np.linalg.norm(Y.T@Y,'fro')))
for s in range(1,11):
    if str(s) in res: continue
    df,tr,te=A.split_info(s,INP); st=df.steady.values; y=df["mode"].values; r={}
    for m in MODELS:
        E=A.emb(INP,"all",m,s); d={}
        # H13
        mte=te&st; Ez=(E[mte]-E[mte].mean(0))/(E[mte].std(0)+1e-8)
        lab=KMeans(4,n_init=10,random_state=0).fit_predict(Ez); d["ari"]=float(adjusted_rand_score(y[mte],lab))
        # H14
        ok=st&(df["mode"].values>=2)&(df.direction.values>=0); a,b=tr&ok,te&ok; yd=df.direction.values
        A1,B1=A.Zs(E[a],E[b]); rf=RandomForestClassifier(40,random_state=0,n_jobs=2,class_weight="balanced").fit(A1[::4],yd[a][::4])
        d["dir"]=float(balanced_accuracy_score(yd[b],rf.predict(B1)))
        # H17
        ok=st&(df["mode"].values==1)&(df.lspeed.values>=0); a,b=tr&ok,te&ok; ys=df.lspeed.values
        A1,B1=A.Zs(E[a],E[b]); rf=RandomForestClassifier(40,random_state=0,n_jobs=2,class_weight="balanced").fit(A1[::4],ys[a][::4])
        d["lspeed"]=float(balanced_accuracy_score(ys[b],rf.predict(B1)))
        r[m]=d
    res[str(s)]=r; json.dump(res,open(OUT,"w")); print("split",s,flush=True)
# H15
if "cka" not in res:
    n=len(A.emb(INP,"all","canon",1)); idx=np.sort(np.random.RandomState(7).choice(n,3000,replace=False))
    out={}
    for m in MODELS:
        Es=[A.emb(INP,"all",m,s)[idx] for s in range(1,11)]
        out[m]=[float(np.mean([cka(Es[i],Es[j]) for j in range(10) if j!=i])) for i in range(10)]
    res["cka"]=out; json.dump(res,open(OUT,"w")); print("cka done")
