import os, json, os, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
sys.path.insert(0,'.')
import cm_analyze as A
INP=os.environ.get("INP","P")
OUT=f"e45_{INP}.json"
res=json.load(open(OUT)) if os.path.exists(OUT) else {}
MODELS=["canon","canon_wp1","w0","statfeat","pca_frame","pca_win","mlp_ae","gru_ae"]
def probe(Etr,ytr,Ete,yte):
    a,b=A.Zs(Etr,Ete)
    lin=LogisticRegression(max_iter=3000,class_weight="balanced").fit(a,ytr)
    rf=RandomForestClassifier(40,random_state=0,n_jobs=2,class_weight="balanced").fit(a[::4],ytr[::4])
    return {"lin":balanced_accuracy_score(yte,lin.predict(b)),"rf":balanced_accuracy_score(yte,rf.predict(b))}
def subjnorm(E,subj):
    out=np.empty_like(E)
    for s in np.unique(subj):
        m=subj==s; mu=E[m].mean(0); sd=E[m].std(0)+1e-6; out[m]=(E[m]-mu)/sd
    return out
for s in range(1,11):
    if str(s) in res: continue
    df,tr,te=A.split_info(s,INP); st=df.steady.values; y=df["mode"].values
    mtr,mte=tr&st,te&st; subj=df.subj_i.values; r={}
    Es={m:A.emb(INP,"all",m,s) for m in MODELS}
    # H11
    cat=np.concatenate([A.Zs(Es["canon"][tr],Es["canon"])[1],A.Zs(Es["statfeat"][tr],Es["statfeat"])[1]],1)
    r["concat"]=probe(cat[mtr],y[mtr],cat[mte],y[mte])
    # H12
    for m in MODELS:
        r["sn_"+m]=probe(*(lambda E:(E[mtr],y[mtr],E[mte],y[mte]))(subjnorm(Es[m],subj)))
        r["raw_"+m]=probe(Es[m][mtr],y[mtr],Es[m][mte],y[mte])
    res[str(s)]=r; json.dump(res,open(OUT,"w")); print("split",s,flush=True)
