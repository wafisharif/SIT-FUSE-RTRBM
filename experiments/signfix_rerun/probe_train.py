"""Convergence probe. Selection criterion is VALIDATION RECONSTRUCTION MSE ONLY (never clustering/W' outcomes).
env: LR, CLIP (float or 'none'), EPOCHS, WARM, TAG, WPZERO(0/1), SEED, TIME_BUDGET_S. Resumable."""
import os, sys, json, time, glob
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
REPO="/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0,REPO)
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V
from sit_fuse_rtrbm.temporal.rt_gated_variance_gaussian_rbm import RTGatedVarianceGaussianRBM as GV
from sit_fuse_rtrbm.temporal.rt_crbm_variance_gaussian_rbm import RTCRBMVarianceGaussianRBM as CV
from sit_fuse_rtrbm.temporal.rt_crbm_full_variance_gaussian_rbm import RTCRBMFullVarianceGaussianRBM as FV
from sit_fuse_rtrbm.temporal.rt_gaussian_rbm import RTGaussianRBM as GF
from sit_fuse_rtrbm.temporal.rtrbm import RTRBM as BR
_MN=os.environ.get("MODEL","variance")
CLS={"variance":V,"gated":GV,"crbm":CV,"full":FV,"gfix":GF,"bern":BR}[_MN]
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
LR=float(os.environ.get("LR","0.001")); CL=os.environ.get("CLIP","1.0"); CLIP=None if CL=="none" else float(CL)
EPOCHS=int(os.environ.get("EPOCHS","10")); WARM=int(os.environ.get("WARM","5")); TAG=os.environ.get("TAG","probe"); SEED=int(os.environ.get("SEED","42"))
BUDGET=int(os.environ.get("TIME_BUDGET_S","100")); T=20
V.negative_particle="sample"; V.grad_clip_norm=CLIP; GF.negative_particle="sample"; GF.grad_clip_norm=CLIP; BR.grad_clip_norm=CLIP
OUT=f"experiments/signfix_rerun/probe/{TAG}"; os.makedirs(OUT,exist_ok=True)
files=sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy")); np.random.seed(SEED); idx=np.random.permutation(len(files))
ntr=int(.7*len(files)); nv=int(.85*len(files)); tr=[files[i] for i in idx[:ntr]]; va=[files[i] for i in idx[ntr:nv]]
from sklearn.preprocessing import MinMaxScaler
sc=MinMaxScaler() if _MN=="bern" else StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in tr]
def win(d):
    n=d.shape[0]-T+1; return np.stack([d[i:i+T] for i in range(n)]).astype(np.float32)
def ds(fs,shuf):
    s=np.concatenate([win(sc.transform(np.load(f).astype(np.float32))) for f in fs]);
    if shuf: s=s[np.random.permutation(len(s))]
    d=SFTemporalDataset(); d.data_full,d.targets_full,d.seq_len,d.transform=s,np.zeros(len(s)),T,None; return d
trd=ds(tr,True); vad=ds(va,False)
P=f"{OUT}/m.pt"; H=f"{OUT}/h.json"; st=time.time()
if os.path.exists(H):
    h=json.load(open(H)); m=torch.load(P,weights_only=False)
else:
    torch.manual_seed(SEED); np.random.seed(SEED); m=CLS(n_visible=80,n_hidden=64,learning_rate=LR,**({"normalize":False,"input_normalize":False} if _MN=="gfix" else {}))
    h={"epoch":0,"train":[],"val":[],"Wp":[],"W":[],"sig":[]}
    if os.environ.get("WPZERO")=="1":
        with torch.no_grad(): m.W_prime.zero_()
    WPM=float(os.environ.get("WP_LR_MULT","1.0"))
    for g in m.optimizer.param_groups:
        if any(p is m.W_prime for p in g["params"]): g["lr"]=LR*WPM
for ep in range(h["epoch"],EPOCHS):
    if hasattr(m,"sigma"): m.sigma.requires_grad_(ep>=WARM)
    if os.environ.get("WPZERO")=="1": m.W_prime.requires_grad_(False)
    m.fit(trd,batch_size=32,epochs=1)
    with torch.no_grad(): vm,_=m.reconstruct(vad)
    h["epoch"]=ep+1; h["train"].append(float(m.history["mse"][-1])); h["val"].append(float(vm))
    h["Wp"].append(float(m.W_prime.norm())); h["W"].append(float(m.W.norm())); h["sig"].append(float(m.sigma.mean()) if hasattr(m,"sigma") else 1.0)
    torch.save(m,P+".tmp"); os.replace(P+".tmp",P); json.dump(h,open(H+".tmp","w")); os.replace(H+".tmp",H)
    if time.time()-st>BUDGET and ep+1<EPOCHS: print(f"[{TAG}] stop at {ep+1}",flush=True); sys.exit(0)
print(f"[{TAG}] DONE lr={LR} clip={CLIP} val={h['val'][-1]:.1f} train={h['train'][-1]:.1f} |W'|={h['Wp'][-1]:.2f} |W|={h['W'][-1]:.2f} sig={h['sig'][-1]:.3f}",flush=True)
