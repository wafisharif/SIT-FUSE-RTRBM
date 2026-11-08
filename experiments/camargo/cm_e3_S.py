import os, json, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
sys.path.insert(0,'.')
import cm_analyze as A
INP=os.environ.get("INP","P")
FR=[0.01,0.05,0.2]; MODELS=["canon","canon_wp1","w0","statfeat","pca_frame","pca_win","mlp_ae","gru_ae"]
import os
res=json.load(open(f"e3_{INP}.json")) if os.path.exists(f"e3_{INP}.json") else {m:{str(f):{"rf":[],"lin":[]} for f in FR} for m in MODELS}
for s in range(1,11):
    if len(res["canon"]["0.2"]["rf"])>=s: continue
    df,tr,te=A.split_info(s,INP)
    mtr=tr&df.steady.values; mte=te&df.steady.values
    y=df["mode"].values; ytr,yte=y[mtr],y[mte]
    idx_all=np.where(mtr)[0]
    for f in FR:
        draws=[]
        for r in range(5):
            rng=np.random.RandomState(10000*s+100*int(f*100)+r)
            sel=[]
            for c in np.unique(ytr):
                ic=np.where(ytr==c)[0]; n=max(2,int(round(f*len(ic))))
                sel.append(rng.choice(ic,n,replace=False))
            draws.append(np.concatenate(sel))
        for m in MODELS:
            E=A.emb(INP,"all",m,s)
            Etr,Ete=E[mtr],E[mte]
            lin_a=[];rf_a=[]
            for sel in draws:
                a,b=A.Zs(Etr[sel],Ete)
                lin=LogisticRegression(max_iter=3000,class_weight="balanced").fit(a,ytr[sel])
                rf=RandomForestClassifier(40,random_state=0,n_jobs=2,class_weight="balanced").fit(a,ytr[sel])
                lin_a.append(balanced_accuracy_score(yte,lin.predict(b))); rf_a.append(balanced_accuracy_score(yte,rf.predict(b)))
            res[m][str(f)]["lin"].append(float(np.mean(lin_a))); res[m][str(f)]["rf"].append(float(np.mean(rf_a)))
    json.dump(res,open(f"e3_{INP}.json","w")); print("split",s,"done",flush=True)
