"""One (model, seed) run of the full evaluation. Resumable (per-epoch checkpoint). env: MODEL, SEED, TIME_BUDGET_S.
Training hyperparameters were fixed beforehand by a validation-reconstruction-MSE-only search (see probe/)."""
import os, sys, json, time, glob
import numpy as np, torch
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from scipy.stats import entropy as sp_entropy
sys_path_hack=None
REPO="/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0,REPO); sys.path.insert(0,REPO+"/experiments/signfix_rerun")
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V
from sit_fuse_rtrbm.temporal.rt_gated_variance_gaussian_rbm import RTGatedVarianceGaussianRBM as GV
from sit_fuse_rtrbm.temporal.rt_crbm_variance_gaussian_rbm import RTCRBMVarianceGaussianRBM as CV
from sit_fuse_rtrbm.temporal.rt_crbm_full_variance_gaussian_rbm import RTCRBMFullVarianceGaussianRBM as FV
from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM as GF
from sit_fuse_rtrbm.temporal.rtrbm import RTRBM as BR
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
from pred_model import PredV
CFG={"predR":dict(cls=PredV,lr=0.3,wpm=1.0),"predN":dict(cls=PredV,lr=0.3,wpm=1.0,markov=True),"canon":dict(cls=V,lr=1.0,wpm=0.01),"w0":dict(cls=V,lr=1.0,wpm=1.0,zero=True),"gated":dict(cls=GV,lr=1.0,wpm=1.0),
     "gnomem":dict(cls=GV,lr=1.0,wpm=1.0,nomem=True),"crbm":dict(cls=CV,lr=0.3,wpm=1.0),
     "canon_wp1":dict(cls=V,lr=1.0,wpm=1.0),"legacy":dict(cls=V,lr=0.001,wpm=1.0),
     "full":dict(cls=FV,lr=1.0,wpm=1.0),"full03":dict(cls=FV,lr=0.3,wpm=1.0),"fullc":dict(cls=FV,lr=0.01,wpm=1.0),"crbm01":dict(cls=CV,lr=0.1,wpm=1.0),"gfix":dict(cls=GF,lr=0.3,wpm=1.0,kw=dict(normalize=False,input_normalize=False)),"bern":dict(cls=BR,lr=0.1,wpm=1.0,minmax=True),
     "cT10":dict(cls=V,lr=1.0,wpm=0.01,T=10),"cT30":dict(cls=V,lr=1.0,wpm=0.01,T=30),"cT40":dict(cls=V,lr=1.0,wpm=0.01,T=40),
     "cH32":dict(cls=V,lr=1.0,wpm=0.01,NH=32),"cH128":dict(cls=V,lr=1.0,wpm=0.01,NH=128)}
MODEL=os.environ["MODEL"]; MASK=os.environ.get("MASK",""); SEED=int(os.environ["SEED"]); BUDGET=int(os.environ.get("TIME_BUDGET_S","100")); cfg=dict(CFG[MODEL]); cfg["lr"]=float(os.environ.get("LR_OVERRIDE",cfg["lr"]))
T=cfg.get("T",20); NV_FULL=80; NH=cfg.get("NH",64); WARM=int(os.environ.get("WARM","15")); TOTAL=int(os.environ.get("TOTAL_EPOCHS","30")); BS=32
V.negative_particle=os.environ.get("NEGP","sample"); V.grad_clip_norm=1.0; GF.negative_particle="sample"; GF.grad_clip_norm=1.0; BR.grad_clip_norm=1.0
if cfg.get("nomem"): GV.memory=False
KEEP=[i for i in range(NV_FULL) if not (MASK=="vel" and 20<=i<40)]; NV=len(KEEP)
OUT=f"experiments/signfix_rerun/predH/{MODEL}{'@'+MASK if MASK else ''}_s{SEED}{os.environ.get('OUTSUF','')}"; os.makedirs(OUT,exist_ok=True)
RES=f"{OUT}/result.json"
if os.path.exists(RES): print("ALREADY_DONE",MODEL,SEED); sys.exit(0)
files=sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy")); np.random.seed(SEED); idx=np.random.permutation(len(files))
ntr=int(.7*len(files)); nv=int(.85*len(files)); trf=[files[i] for i in idx[:ntr]]; vaf=[files[i] for i in idx[ntr:nv]]; tef=[files[i] for i in idx[nv:]]
sc=MinMaxScaler() if cfg.get("minmax") else StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in trf]
def win(d):
    n=d.shape[0]-T+1; return np.stack([d[i:i+T] for i in range(n)]).astype(np.float32)
def build(fs,shuf):
    ws=[win(sc.transform(np.load(f).astype(np.float32))) for f in fs]
    phase=np.concatenate([np.linspace(0,1,len(w)) for w in ws]); s=np.concatenate(ws)
    if shuf:
        p=np.random.permutation(len(s)); s=s[p]; phase=phase[p]
    sm=np.ascontiguousarray(s[:,:,KEEP])
    d=SFTemporalDataset(); d.data_full,d.targets_full,d.seq_len,d.transform=sm,np.zeros(len(s)),T,None
    return d,s,phase
trd,_,_=build(trf,True); vad,_,_=build(vaf,False); tvd,tvw,tvph=build(trf+vaf,False); ted,tew,teph=build(tef,False)
P=f"{OUT}/m.pt"; H=f"{OUT}/h.json"; st=time.time()
if os.path.exists(H):
    h=json.load(open(H)); m=torch.load(P,weights_only=False)
else:
    torch.manual_seed(SEED); m=cfg["cls"](n_visible=NV,n_hidden=NH,learning_rate=cfg["lr"],**cfg.get("kw",{}))
    if cfg.get("markov"): m.markov=True
    m.lam=float(os.environ.get("LAM","1.0"))
    if cfg.get("zero"):
        with torch.no_grad(): m.W_prime.zero_()
    for g in m.optimizer.param_groups:
        if any(p is m.W_prime for p in g["params"]): g["lr"]=cfg["lr"]*cfg["wpm"]
    h={"epoch":0,"train":[],"val":[],"sig":[]}
for ep in range(h["epoch"],TOTAL):
    if hasattr(m,"sigma"): m.sigma.requires_grad_(ep>=WARM)
    if cfg.get("zero"): m.W_prime.requires_grad_(False)
    try:
        m.fit(trd,batch_size=BS,epochs=1)
    except RuntimeError as ex:  # numerical divergence (NaN probabilities in Bernoulli sampling)
        json.dump({"model":MODEL,"seed":SEED,"mask":MASK,"diverged":True,"epoch":ep,"error":str(ex)[:120]},open(RES,"w"))
        print(f"[{MODEL} s{SEED}] DIVERGED at epoch {ep}",flush=True); sys.exit(0)
    with torch.no_grad(): vm,_=m.reconstruct(vad)
    h["epoch"]=ep+1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm)); h["sig"].append(float(m.sigma.mean()) if hasattr(m,"sigma") else 1.0)
    torch.save(m,P+".tmp"); os.replace(P+".tmp",P); json.dump(h,open(H+".tmp","w")); os.replace(H+".tmp",H)
    if time.time()-st>BUDGET and ep+1<TOTAL: print(f"[{MODEL} s{SEED}] ckpt {ep+1}/{TOTAL}",flush=True); sys.exit(0)
# ---------------- evaluation ----------------
def embed(w):
    out=[]
    with torch.no_grad():
        for s in range(0,len(w),1024): out.append(m.forward(torch.as_tensor(w[s:s+1024])).mean(1))
    return torch.cat(out).numpy()
etv=embed(np.ascontiguousarray(tvw[:,:,KEEP])); ete=embed(np.ascontiguousarray(tew[:,:,KEEP]))
km=KMeans(10,n_init=20,random_state=SEED).fit(etv); a=km.labels_
def ent(l): c=np.bincount(l,minlength=10)/len(l); return float(sp_entropy(c[c>0])/np.log(10))
r={"model":MODEL,"seed":SEED,"cfg":{k:(v if not isinstance(v,type) else v.__name__) for k,v in cfg.items() if k!="kw"}}
r["train_mse_final"]=h["train"][-1]; r["val_mse_final"]=h["val"][-1]; r["sigma_mean"]=h["sig"][-1]
r["tv_sil"]=float(silhouette_score(etv,a,sample_size=5000,random_state=SEED)); r["tv_ent"]=ent(a); r["tv_min_cluster"]=int(np.bincount(a).min()); r["tv_max_cluster"]=int(np.bincount(a).max())
ta=km.predict(ete); r["te_sil"]=float(silhouette_score(ete,ta,sample_size=5000,random_state=SEED)); r["te_ent"]=ent(ta)
pc=PCA(2).fit(etv).explained_variance_ratio_; r["pc1"]=float(pc[0]); r["pc2"]=float(pc[1])
with torch.no_grad(): tm,rec=m.reconstruct(ted)
r["test_mse"]=float(tm); x=torch.as_tensor(np.ascontiguousarray(tew[:,:,KEEP])); var=x.reshape(-1,NV).var(0); err=((x-rec)**2).reshape(-1,NV).mean(0); r2=(1-err/var).numpy()
G={"qpos":range(0,20),"qvel":range(20,40),"tip":range(40,43),"reach":range(43,46),"act":range(46,80)}
r["r2_groups"]={k:float(np.median([r2[KEEP.index(i)] for i in v])) for k,v in G.items() if all(i in KEEP for i in v)}; r["r2_median"]=float(np.median(r2)); r["r2_neg"]=int((r2<0).sum())
def tg(w,ph):
    return {"phase":ph,"reach_mean":w[:,:,43:46].mean((1,2)),"reach_trend":w[:,-5:,43:46].mean((1,2))-w[:,:5,43:46].mean((1,2)),
            "speed":np.abs(w[:,:,20:40]).mean((1,2)),"vel_change":np.abs(w[:,-5:,20:40].mean(1)-w[:,:5,20:40].mean(1)).mean(1),
            "vel_dir":w[:,:,20:40].mean((1,2)),"qvel_last":w[:,-1,20:40]}
ttr,tte=tg(tvw,tvph),tg(tew,teph); mu,sd=etv.mean(0),etv.std(0)+1e-8
r["probe_r2"]={k:float(Ridge(alpha=1.0).fit((etv-mu)/sd,ttr[k]).score((ete-mu)/sd,tte[k])) for k in ttr}
r["mask"]=MASK
if True:  # round-2 E2: one-step-ahead prior prediction + reference predictors (same test windows, t>=5)
    sys.path.insert(0,f"{REPO}/experiments/signfix_rerun"); import round2_common as R2
    r.update(R2.pred_metrics(tew,m.predict_seq(torch.as_tensor(tew)).numpy()))
    for k_,p_ in R2.reference_predictors(trd.data_full,tew).items(): r[f"ref_{k_}_skill"]=R2.pred_metrics(tew,p_)["pred_skill"]
# NMI of clusters with phase bins
from sklearn.metrics import normalized_mutual_info_score as NMI
r["nmi_phase"]=float(NMI(np.digitize(tvph,np.linspace(0,1,11)[1:-1]),a))
json.dump(r,open(RES+".tmp","w"),indent=1); os.replace(RES+".tmp",RES)
np.save(f"{OUT}/etv.npy",etv.astype(np.float16)); np.save(f"{OUT}/ete.npy",ete.astype(np.float16))
for f in (() if os.environ.get("KEEP") else ("m.pt",)): 
    try: os.remove(f"{OUT}/{f}")
    except OSError: pass
print(f"[{MODEL} s{SEED}] DONE test_mse={r['test_mse']:.1f} tv_sil={r['tv_sil']:.3f} probe={r['probe_r2']}",flush=True)
