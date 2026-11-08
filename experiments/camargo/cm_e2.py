import sys, os, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0,'.')
import logging; logging.disable(logging.CRITICAL)
import cm_run, cm_split as S, cm_analyze as A
T=30; NW=1000
OUT="e2.json"
res=json.load(open(OUT)) if os.path.exists(OUT) else {}

def masks(n,C,kind,rng):
    m=np.zeros((n,T,C),bool)
    for i in range(n):
        if kind=="frame": m[i,rng.choice(T,9,replace=False),:]=True
        else: m[i,:,rng.choice(C,3,replace=False)]=True
    return m

def rbm_impute(model,x,m,K=5):
    xt=torch.as_tensor(x); mt=torch.as_tensor(m)
    N=len(x); h=model.h0.unsqueeze(0).expand(N,-1); out=[]
    with torch.no_grad():
        for t in range(T):
            xo=xt[:,t,:]; mk=mt[:,t,:]
            v=torch.where(mk,torch.zeros_like(xo),xo)
            for _ in range(K):
                probs,_=model.hidden_sampling(v,h)
                rec=F.linear(probs,model.W,model.a)
                v=torch.where(mk,rec,xo)
            probs,_=model.hidden_sampling(v,h); h=probs; out.append(v)
    return torch.stack(out,1).numpy()

def interp(x,m):
    out=x.copy()
    for i in range(len(x)):
        obs=np.where(~m[i,:,0])[0]
        for c in range(x.shape[2]): out[i,:,c]=np.interp(np.arange(T),obs,x[i,obs,c])
    return out

def gauss(trw,x,m):
    X=trw.reshape(len(trw),-1); mu=X.mean(0); Cv=np.cov(X.T)+1e-2*np.eye(X.shape[1])
    out=x.copy().reshape(len(x),-1); mm=m.reshape(len(x),-1)
    for i in range(len(x)):
        mi=mm[i]; o=~mi
        if mi.any(): out[i,mi]=mu[mi]+Cv[np.ix_(mi,o)]@np.linalg.solve(Cv[np.ix_(o,o)],out[i,o]-mu[o])
    return out.reshape(x.shape)

class MAE(nn.Module):
    def __init__(s,d):
        super().__init__(); s.e=nn.Sequential(nn.Linear(2*d,64),nn.Sigmoid()); s.d=nn.Linear(64,d)
    def forward(s,x,mk): return s.d(s.e(torch.cat([x*(1-mk),mk],1)))

def train_mae(trw,seed):
    torch.manual_seed(seed); rng=np.random.RandomState(seed)
    d=trw.shape[1]*trw.shape[2]; net=MAE(d); opt=torch.optim.Adam(net.parameters(),1e-3)
    X=torch.as_tensor(trw.reshape(len(trw),-1))
    for ep in range(30):
        perm=torch.randperm(len(X))
        for b in range(0,len(X),64):
            xb=X[perm[b:b+64]]; n=len(xb)
            kind="frame" if rng.rand()<0.5 else "chan"
            mk=torch.as_tensor(masks(n,trw.shape[2],kind,rng).reshape(n,-1)).float()
            loss=((net(xb,mk)-xb)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return net

for seed in range(1,11):
    if str(seed) in res: continue
    sp=S.get_split(seed,"P"); Z=sp["Z"]; df=sp["df"]
    te=df.subj_i.isin(sp["te_subj"]).values & df.steady.values
    rng=np.random.RandomState(500+seed)
    idx=rng.choice(np.where(te)[0],min(NW,te.sum()),replace=False)
    x=Z[idx]; trw=Z[sp["tr"]]
    model=torch.load(f"runs/P_all/canon_s{seed}/m.pt",weights_only=False); model.eval()
    net=train_mae(trw,seed); r={}
    for kind in ("frame","chan"):
        m=masks(len(x),x.shape[2],kind,np.random.RandomState(900+seed))
        preds={"mean":np.where(m,0.0,x),"rbm":rbm_impute(model,x,m),"gauss":gauss(trw,x,m)}
        with torch.no_grad():
            mk=torch.as_tensor(m.reshape(len(x),-1)).float(); xx=torch.as_tensor(x.reshape(len(x),-1))
            preds["mae"]=torch.where(mk.bool(),net(xx,mk),xx).numpy().reshape(x.shape)
        if kind=="frame": preds["interp"]=interp(x,m)
        r[kind]={k:float(np.sqrt(((p-x)[m]**2).mean())) for k,p in preds.items()}
    res[str(seed)]=r; json.dump(res,open(OUT,"w")); print("seed",seed,r,flush=True)
